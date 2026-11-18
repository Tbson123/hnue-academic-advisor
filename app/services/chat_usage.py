"""Per-user chat quota and the usage ledger behind the student widget and the admin dashboard.

Rules the user fixed on 14/11/2026: one rolling window (24 h by default), 50 turns, the limit blocks with 429
and tells the user when the next turn opens, ADMIN accounts are never blocked but are still recorded.
18/11/2026: a turn the system itself failed (status ERROR or AI_UNAVAILABLE) gives the turn back; cancelled and
regenerated turns still count. Failed attempts remain capped so an outage cannot be retried without end.
15/11/2026: only accounts signed in with Google on an @hnue.edu.vn address (the school's Google accounts,
email verified by Google) get CHAT_TURN_LIMIT; every other account (personal Google, or registered with a
password, whose email is never verified) gets CHAT_TURN_LIMIT_EXTERNAL (5) in the same window.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta, timezone

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import AppUser, ChatUsageEvent


# Outcomes caused by the system, not by the person: these turns do not spend the quota.
SYSTEM_FAILURE_STATUSES = ("ERROR", "AI_UNAVAILABLE")
# Failed turns still call models, so all attempts together stay below this multiple of the limit.
ATTEMPT_CAP_MULTIPLIER = 3


class ChatQuotaExceeded(Exception):
    def __init__(self, limit: int, window_hours: int, reset_at: datetime, *, attempts_capped: bool = False):
        self.limit, self.window_hours, self.reset_at = limit, window_hours, reset_at
        reason = ("Hệ thống đang gặp lỗi và bạn đã thử lại quá nhiều lần. " if attempts_capped
                  else f"Bạn đã dùng hết {limit} lượt hỏi trong {window_hours} giờ. ")
        super().__init__(f"{reason}Lượt tiếp theo mở lúc {_local_clock(reset_at)}.")


class ChatBudgetExceeded(ChatQuotaExceeded):
    """Today's AI spending cap for the whole app is used up."""

    def __init__(self, reset_at: datetime):
        self.limit, self.window_hours, self.reset_at = 0, 24, reset_at
        Exception.__init__(self, f"Hôm nay app đã dùng hết ngân sách AI. Bạn quay lại sau {_local_clock(reset_at)} nhé.")


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


VN_TZ = timezone(timedelta(hours=7))


def _local_clock(value: datetime) -> str:
    # The app serves Vietnamese students; the message is for people, the API also returns the ISO value.
    return _aware(value).astimezone(VN_TZ).strftime("%H:%M ngày %d/%m")


def _window_start(now: datetime, window_hours: int) -> datetime:
    return now - timedelta(hours=window_hours)


HNUE_EMAIL_DOMAIN = "@hnue.edu.vn"


def _exempt(user: AppUser) -> bool:
    return user.role == "ADMIN"


def _school_verified(email: str | None, google_subject: str | None) -> bool:
    return bool(google_subject) and (email or "").strip().casefold().endswith(HNUE_EMAIL_DOMAIN)


def is_external(user: AppUser) -> bool:
    return not _school_verified(user.email, user.google_subject)


def turn_limit(user: AppUser, settings=None) -> int:
    settings = settings or get_settings()
    return settings.chat_turn_limit_external if is_external(user) else settings.chat_turn_limit


def start_turn(db: Session, user: AppUser, session_id: str, turn_id: str) -> ChatUsageEvent:
    """Record the request and enforce the quota in one transaction.

    The user row is locked so two simultaneous requests from the same account cannot both pass the count.
    Raises ChatQuotaExceeded before anything is written when the window is full.
    """
    settings = get_settings()
    limit, window_hours = turn_limit(user, settings), settings.chat_quota_window_hours
    now = _now()
    if not _exempt(user):
        budget = budget_state(db, now)
        if budget["exhausted"]:
            raise ChatBudgetExceeded(datetime.fromisoformat(budget["resets_at"]))
    with db.begin_nested() if db.in_transaction() else db.begin():
        if not _exempt(user):
            db.execute(select(AppUser.id).where(AppUser.id == user.id).with_for_update())
            since = _window_start(now, window_hours)
            in_window = (ChatUsageEvent.user_id == user.id, ChatUsageEvent.created_at >= since)
            counted = ChatUsageEvent.status.not_in(SYSTEM_FAILURE_STATUSES)
            used = db.scalar(select(func.count()).select_from(ChatUsageEvent).where(*in_window, counted)) or 0
            attempts = db.scalar(select(func.count()).select_from(ChatUsageEvent).where(*in_window)) or 0
            capped = used < limit and attempts >= limit * ATTEMPT_CAP_MULTIPLIER
            if used >= limit or capped:
                conditions = in_window if capped else (*in_window, counted)
                oldest = db.scalar(select(func.min(ChatUsageEvent.created_at)).where(*conditions))
                reset_at = _aware(oldest) + timedelta(hours=window_hours) if oldest else now
                raise ChatQuotaExceeded(limit, window_hours, reset_at, attempts_capped=capped)
        event = ChatUsageEvent(user_id=user.id, session_id=session_id, turn_id=turn_id, created_at=now)
        db.add(event)
        db.flush()
    db.commit()
    return event


def finish_turn(db: Session, event_id: int, *, status: str, request_id: str | None,
                meter=None, started_at: datetime | None = None) -> None:
    event = db.get(ChatUsageEvent, event_id)
    if event is None:
        return
    event.status = status[:32]
    event.request_id = request_id
    event.finished_at = _now()
    if started_at is not None:
        event.duration_ms = int((event.finished_at - _aware(started_at)).total_seconds() * 1000)
    if meter is not None:
        event.llm_calls = len(meter.calls)
        event.input_tokens = meter.input_tokens
        event.output_tokens = meter.output_tokens
        event.total_tokens = meter.total_tokens
        event.models = meter.by_model() or None
    db.commit()


def budget_state(db: Session, now: datetime | None = None) -> dict:
    """Gemini spending today (Vietnam calendar day) against the optional daily cap."""
    now = now or _now()
    day_start = now.astimezone(VN_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    resets_at = day_start + timedelta(days=1)
    tokens = db.execute(select(func.coalesce(func.sum(ChatUsageEvent.input_tokens), 0),
                               func.coalesce(func.sum(ChatUsageEvent.output_tokens), 0))
                        .where(ChatUsageEvent.created_at >= day_start)).one()
    spent, limit = _cost(int(tokens[0]), int(tokens[1])), get_settings().gemini_daily_budget_usd
    return {"limit_usd": limit, "spent_today_usd": spent, "resets_at": resets_at.isoformat(),
            "exhausted": limit is not None and spent is not None and spent >= limit}


def usage_summary(db: Session, user: AppUser) -> dict:
    """What the student widget shows: used/remaining in the window and when the oldest turn expires."""
    settings = get_settings()
    limit, window_hours = turn_limit(user, settings), settings.chat_quota_window_hours
    now = _now()
    since = _window_start(now, window_hours)
    rows = db.execute(select(ChatUsageEvent.created_at).where(
        ChatUsageEvent.user_id == user.id, ChatUsageEvent.created_at >= since,
        ChatUsageEvent.status.not_in(SYSTEM_FAILURE_STATUSES))
        .order_by(ChatUsageEvent.created_at)).scalars().all()
    used = len(rows)
    unlimited = _exempt(user)
    remaining = None if unlimited else max(0, limit - used)
    oldest = _aware(rows[0]) if rows else None
    # When the window is full, the next turn opens as soon as the oldest one leaves the window.
    # Otherwise the counter is fully restored once the newest turn leaves it.
    newest = _aware(rows[-1]) if rows else None
    return {
        "limit": None if unlimited else limit,
        "window_hours": window_hours,
        "used": used,
        "remaining": remaining,
        "unlimited": unlimited,
        "tier": "admin" if unlimited else "external" if is_external(user) else "hnue",
        "percent_remaining": None if unlimited else round(100 * remaining / limit),
        "next_slot_at": (oldest + timedelta(hours=window_hours)).isoformat() if oldest and not unlimited and remaining == 0 else None,
        "window_clear_at": (newest + timedelta(hours=window_hours)).isoformat() if newest else None,
        "now": now.isoformat(),
    }


# ---- admin statistics -------------------------------------------------------------------------

def _day(value: datetime) -> str:
    return _aware(value).astimezone(VN_TZ).date().isoformat()


def _cost(input_tokens: int, output_tokens: int) -> float | None:
    settings = get_settings()
    if settings.gemini_price_input_per_million is None or settings.gemini_price_output_per_million is None:
        return None
    return round(input_tokens / 1e6 * settings.gemini_price_input_per_million
                 + output_tokens / 1e6 * settings.gemini_price_output_per_million, 4)


def admin_overview(db: Session, days: int = 30) -> dict:
    """Growth and spend over the last `days` days, bucketed by Vietnam calendar day."""
    days = max(1, min(int(days), 366))
    now = _now()
    since = now - timedelta(days=days)
    users = db.execute(select(AppUser.id, AppUser.created_at, AppUser.role, AppUser.is_active)).all()
    events = db.execute(select(ChatUsageEvent.user_id, ChatUsageEvent.created_at, ChatUsageEvent.status,
                               ChatUsageEvent.input_tokens, ChatUsageEvent.output_tokens,
                               ChatUsageEvent.total_tokens, ChatUsageEvent.models, ChatUsageEvent.duration_ms)
                        .where(ChatUsageEvent.created_at >= since)).all()
    # Fixed 7/30-day windows, independent of the `days` chosen for the charts.
    active_7d, active_30d = (db.scalar(select(func.count(func.distinct(ChatUsageEvent.user_id)))
                                       .where(ChatUsageEvent.created_at >= now - timedelta(days=n))) or 0
                             for n in (7, 30))
    all_time = db.execute(select(func.count(ChatUsageEvent.id), func.coalesce(func.sum(ChatUsageEvent.input_tokens), 0),
                                 func.coalesce(func.sum(ChatUsageEvent.output_tokens), 0))).one()

    day_keys = [(now - timedelta(days=offset)).astimezone(VN_TZ).date().isoformat()
                for offset in range(days - 1, -1, -1)]
    new_users = defaultdict(int)
    for _, created, _, _ in users:
        new_users[_day(created)] += 1
    turns_by_day = defaultdict(int)
    tokens_by_day = defaultdict(lambda: {"input": 0, "output": 0})
    active_by_day = defaultdict(set)
    status_counts = defaultdict(int)
    models = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    durations = []
    for user_id, created, status, inp, out, total, per_model, duration in events:
        key = _day(created)
        turns_by_day[key] += 1
        tokens_by_day[key]["input"] += inp or 0
        tokens_by_day[key]["output"] += out or 0
        active_by_day[key].add(user_id)
        status_counts[status or "UNKNOWN"] += 1
        for name, row in (per_model or {}).items():
            for field in ("calls", "input_tokens", "output_tokens", "total_tokens"):
                models[name][field] += int(row.get(field) or 0)
        if duration is not None:
            durations.append(duration)
    durations.sort()
    cumulative, running = {}, 0
    for key in sorted(new_users):
        running += new_users[key]
        cumulative[key] = running
    before_window = sum(count for key, count in new_users.items() if key < day_keys[0])
    growth, total_so_far = [], before_window
    for key in day_keys:
        total_so_far += new_users.get(key, 0)
        growth.append({"day": key, "new_users": new_users.get(key, 0), "total_users": total_so_far,
                       "turns": turns_by_day.get(key, 0), "active_users": len(active_by_day.get(key, ())),
                       "input_tokens": tokens_by_day[key]["input"], "output_tokens": tokens_by_day[key]["output"]})
    window_input = sum(row["input_tokens"] for row in growth)
    window_output = sum(row["output_tokens"] for row in growth)
    return {
        "days": days,
        "generated_at": now.isoformat(),
        "users": {
            "total": len(users),
            "active": sum(1 for _, _, _, active in users if active),
            "admins": sum(1 for _, _, role, _ in users if role == "ADMIN"),
            "active_7d": active_7d,
            "active_30d": active_30d,
            "new_in_window": sum(new_users.get(key, 0) for key in day_keys),
        },
        "turns": {
            "in_window": len(events),
            "all_time": int(all_time[0]),
            "by_status": dict(status_counts),
            "median_duration_ms": durations[len(durations) // 2] if durations else None,
        },
        "tokens": {
            "window_input": window_input,
            "window_output": window_output,
            "window_total": window_input + window_output,
            "all_time_input": int(all_time[1]),
            "all_time_output": int(all_time[2]),
            "window_cost_usd": _cost(window_input, window_output),
            "all_time_cost_usd": _cost(int(all_time[1]), int(all_time[2])),
            "price_configured": _cost(0, 0) is not None,
            "by_model": dict(models),
        },
        "by_day": growth,
        "budget": budget_state(db, now),
    }


def account_activity(db: Session, user_ids: list[int]) -> dict[int, dict]:
    """Turns spent in the current quota window and the last turn, for the admin account list."""
    if not user_ids:
        return {}
    since = _window_start(_now(), get_settings().chat_quota_window_hours)
    spent = and_(ChatUsageEvent.created_at >= since, ChatUsageEvent.status.not_in(SYSTEM_FAILURE_STATUSES))
    rows = db.execute(select(ChatUsageEvent.user_id, func.count(ChatUsageEvent.id).filter(spent),
                             func.max(ChatUsageEvent.created_at))
                      .where(ChatUsageEvent.user_id.in_(user_ids)).group_by(ChatUsageEvent.user_id)).all()
    return {user_id: {"used": int(used), "last_turn_at": _aware(last).isoformat() if last else None}
            for user_id, used, last in rows}


def admin_users(db: Session, days: int = 30, limit: int = 200) -> list[dict]:
    """Per-account turns and tokens in the window, the table an admin bills from."""
    days = max(1, min(int(days), 366))
    since = _now() - timedelta(days=days)
    rows = db.execute(
        select(AppUser.id, AppUser.username, AppUser.full_name, AppUser.student_id, AppUser.role, AppUser.created_at,
               AppUser.email, AppUser.google_subject,
               func.count(ChatUsageEvent.id), func.coalesce(func.sum(ChatUsageEvent.input_tokens), 0),
               func.coalesce(func.sum(ChatUsageEvent.output_tokens), 0), func.max(ChatUsageEvent.created_at))
        .outerjoin(ChatUsageEvent, (ChatUsageEvent.user_id == AppUser.id) & (ChatUsageEvent.created_at >= since))
        .group_by(AppUser.id).order_by(func.count(ChatUsageEvent.id).desc(), AppUser.id).limit(limit)).all()
    return [{
        "user_id": uid, "username": username, "full_name": full_name, "student_id": student_id, "role": role,
        "account_type": "hnue" if _school_verified(email, google_subject) else "external",
        "joined_at": _aware(created).isoformat(), "turns": int(turns),
        "input_tokens": int(inp), "output_tokens": int(out), "total_tokens": int(inp) + int(out),
        "cost_usd": _cost(int(inp), int(out)), "last_turn_at": _aware(last).isoformat() if last else None,
    } for uid, username, full_name, student_id, role, created, email, google_subject, turns, inp, out, last in rows]
