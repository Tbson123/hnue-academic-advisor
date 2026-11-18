from __future__ import annotations

import html
import re
import smtplib
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from typing import Callable

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.services.knowledge_inference import RemoteKnowledgeModels
from app.services.notice_highlights import PENDING, TITLE_ONLY, Scorer, build_highlights
from app.integrations.dtdh_portal import DTDHPortalClient, PortalNoticeCandidate
from app.models.entities import (CrawlRun, NoticeDelivery, NotificationRecipient,
                                 PortalNotice)


NOTICE_CATEGORY_LABELS = {1013: "Quy chế - quy định", 1014: "Học phí - học bổng"}
MONITORED_CATEGORIES = frozenset({11, *NOTICE_CATEGORY_LABELS})
DUPLICATE_WINDOW = timedelta(days=7)

STUDENT_EMAIL_PATTERN = re.compile(
    r"^stu(?P<student_id>[0-9]{6,12})@hnue\.edu\.vn$", re.IGNORECASE,
)


def validate_student_email(value: str) -> tuple[str, str]:
    normalized = value.strip().casefold()
    match = STUDENT_EMAIL_PATTERN.fullmatch(normalized)
    if match is None:
        raise ValueError("Email phải có dạng stu[ID]@hnue.edu.vn, ví dụ stu900000044@hnue.edu.vn")
    return normalized, match.group("student_id")


def add_recipient(db: Session, owner_user_id: int, email: str) -> NotificationRecipient:
    normalized, student_id = validate_student_email(email)
    existing = db.scalar(select(NotificationRecipient).where(
        NotificationRecipient.email == normalized,
    ))
    if existing is not None:
        if existing.owner_user_id == owner_user_id and not existing.is_active:
            existing.is_active = True
            db.commit()
            db.refresh(existing)
            return existing
        raise ValueError("Email hoặc mã sinh viên này đã có trong danh sách nhận tin")
    row = NotificationRecipient(
        owner_user_id=owner_user_id,
        email=normalized,
        student_id=student_id,
    )
    db.add(row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ValueError("Email hoặc mã sinh viên này đã có trong danh sách nhận tin") from exc
    db.refresh(row)
    return row


def claim_recipient(db: Session, owner_user_id: int, email: str) -> NotificationRecipient:
    """Google has just proved this person owns the mailbox, so its subscription belongs to them."""
    normalized, student_id = validate_student_email(email)
    row = db.scalar(select(NotificationRecipient).where(or_(
        NotificationRecipient.email == normalized,
        NotificationRecipient.student_id == student_id,
    ))) or db.scalar(select(NotificationRecipient).where(NotificationRecipient.owner_user_id == owner_user_id))
    if row is None:
        row = NotificationRecipient(owner_user_id=owner_user_id, email=normalized, student_id=student_id)
        db.add(row)
    row.owner_user_id, row.email, row.student_id, row.is_active = owner_user_id, normalized, student_id, True
    db.commit()
    db.refresh(row)
    return row


@dataclass(frozen=True)
class CrawlSummary:
    run_id: int
    status: str
    fetched_count: int
    inserted_count: int
    queued_email_count: int
    sent_email_count: int
    initial_sync: bool


def _upsert_notice(db: Session, candidate: PortalNoticeCandidate) -> tuple[PortalNotice, bool]:
    row = db.scalar(select(PortalNotice).where(
        PortalNotice.source == candidate.source,
        PortalNotice.external_id == candidate.external_id,
    ))
    if row is not None:
        if row.payload_hash != candidate.payload_hash:
            row.category = candidate.category
            row.title = candidate.title
            row.summary = candidate.summary
            row.body_text = candidate.body_text
            row.source_url = candidate.source_url
            row.links = candidate.links
            row.published_at = candidate.published_at
            row.payload_hash = candidate.payload_hash
            row.category_id = candidate.category_id
            row.highlights = None
            row.highlight_mode = PENDING
        return row, False
    row = PortalNotice(**candidate.model_dump())
    db.add(row)
    db.flush()
    return row, True


def _normalized_title(title: str) -> str:
    return " ".join(title.strip("\ufeff ").casefold().split())


def _link_duplicate(db: Session, notice: PortalNotice) -> None:
    """The school can post one document in several categories; keep a single card and email."""
    candidates = db.scalars(select(PortalNotice).where(
        PortalNotice.id != notice.id,
        PortalNotice.duplicate_of_id.is_(None),
        PortalNotice.published_at >= notice.published_at - DUPLICATE_WINDOW,
        PortalNotice.published_at <= notice.published_at + DUPLICATE_WINDOW,
    ).order_by(PortalNotice.id))
    title = _normalized_title(notice.title)
    primary = next((row for row in candidates if _normalized_title(row.title) == title), None)
    if primary is None:
        notice.label = NOTICE_CATEGORY_LABELS.get(notice.category_id)
        return
    notice.duplicate_of_id = primary.id
    primary.label = primary.label or NOTICE_CATEGORY_LABELS.get(notice.category_id)


def _remote_scorer(settings: Settings) -> Scorer | None:
    if not settings.knowledge_inference_url or not settings.knowledge_inference_token_file:
        return None
    return RemoteKnowledgeModels(
        settings.knowledge_inference_url, settings.knowledge_embedding_model_id,
        settings.knowledge_reranker_model_id, settings.knowledge_inference_token_file,
        timeout=settings.knowledge_inference_timeout_seconds,
    ).score


def refresh_highlights(db: Session, scorer: Scorer | None, limit: int = 200) -> int:
    """Notices stay usable when the model is down: they keep the excerpt and retry next run."""
    rows = list(db.scalars(select(PortalNotice).where(
        PortalNotice.highlight_mode == PENDING,
        PortalNotice.duplicate_of_id.is_(None),
    ).order_by(PortalNotice.published_at.desc()).limit(limit)))
    done = 0
    for row in rows:
        try:
            mode, sentences = build_highlights(row.title, row.body_text, scorer)
        except (RuntimeError, ValueError, OSError):
            # Same service for the remaining rows: do not wait for every timeout.
            scorer = None
            mode, sentences = build_highlights(row.title, row.body_text, None)
        row.highlight_mode, row.highlights = mode, sentences
        done += mode != PENDING
    db.commit()
    return done


def seconds_until_due(db: Session, settings: Settings, now: datetime | None = None) -> float:
    last = db.scalar(select(func.max(CrawlRun.finished_at)).where(CrawlRun.status == "SUCCESS"))
    if last is None:
        return 0
    due = last + timedelta(minutes=settings.notice_crawl_interval_minutes)
    return max(0.0, (due - (now or datetime.utcnow())).total_seconds())


def _lookback_days(db: Session, settings: Settings) -> int:
    """Cover the whole gap after downtime so a long outage cannot skip notices."""
    last = db.scalar(select(func.max(CrawlRun.finished_at)).where(CrawlRun.status == "SUCCESS"))
    gap = (datetime.utcnow() - last).days + 2 if last else 0
    return min(365, max(settings.notice_lookback_days, gap))


def _card_text(notice: PortalNotice) -> list[str]:
    if notice.highlights:
        return list(notice.highlights)
    if notice.highlight_mode == TITLE_ONLY:
        return []
    return [notice.summary] if notice.summary else []


def _queue_deliveries(db: Session, notice: PortalNotice) -> int:
    recipients = list(db.scalars(select(NotificationRecipient).where(
        NotificationRecipient.is_active.is_(True),
    )))
    for recipient in recipients:
        db.add(NoticeDelivery(notice_id=notice.id, recipient_id=recipient.id))
    return len(recipients)


def _email_for(notice: PortalNotice, recipient: NotificationRecipient, from_email: str) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = f"[HNUE] {notice.title}"
    message["From"] = from_email
    message["To"] = recipient.email
    date_text = notice.published_at.strftime("%d/%m/%Y %H:%M")
    lines = _card_text(notice)
    plain = "\n".join(f"- {line}" for line in lines) if notice.highlights else "\n".join(lines)
    message.set_content(
        f"{notice.title}\n\nNgày đăng: {date_text}\n\n{plain}\n\n"
        f"Xem thông báo gốc: {notice.source_url}\n"
    )
    message.add_alternative(
        "<div style='font-family:Arial,sans-serif;max-width:640px;margin:auto;color:#17342c'>"
        "<p style='font-size:12px;color:#6d817a'>THÔNG BÁO MỚI TỪ HNUE</p>"
        f"<h2 style='font-size:21px'>{html.escape(notice.title)}</h2>"
        f"<p style='color:#6d817a'>Ngày đăng: {html.escape(date_text)}</p>"
        + "".join(f"<p style='line-height:1.6'>{html.escape(line)}</p>" for line in lines) +
        f"<p><a href='{html.escape(notice.source_url, quote=True)}' "
        "style='display:inline-block;background:#173f36;color:white;padding:10px 16px;"
        "border-radius:8px;text-decoration:none'>Xem thông báo gốc</a></p>"
        "<hr style='border:0;border-top:1px solid #e2e9e5;margin-top:28px'>"
        "<p style='font-size:11px;color:#82928d'>Email tự động từ HNUE Academic Advisor.</p></div>",
        subtype="html",
    )
    return message


def send_pending_deliveries(db: Session, settings: Settings, limit: int = 200) -> int:
    if not settings.smtp_host or not settings.smtp_from_email:
        return 0
    deliveries = list(db.scalars(select(NoticeDelivery).where(
        NoticeDelivery.status.in_(["PENDING", "FAILED"]),
        NoticeDelivery.attempts < 3,
    ).order_by(NoticeDelivery.created_at).limit(limit)))
    if not deliveries:
        return 0

    smtp_factory = smtplib.SMTP_SSL if settings.smtp_ssl else smtplib.SMTP
    sent = 0
    handled: set[int] = set()
    oldest_allowed = datetime.utcnow() - timedelta(days=settings.notice_delivery_max_age_days)
    try:
        with smtp_factory(settings.smtp_host, settings.smtp_port, timeout=30) as server:
            if settings.smtp_starttls and not settings.smtp_ssl:
                server.starttls()
            if settings.smtp_username:
                server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
            for delivery in deliveries:
                handled.add(delivery.id)
                delivery.attempts += 1
                notice = db.get(PortalNotice, delivery.notice_id)
                recipient = db.get(NotificationRecipient, delivery.recipient_id)
                if notice is None or recipient is None or not recipient.is_active or not recipient.owner.is_active:
                    delivery.status = "SKIPPED"
                    delivery.last_error = "Notice hoặc recipient không còn hoạt động"
                    continue
                if delivery.created_at < oldest_allowed:
                    # Mail queued while SMTP was off is stale news by the time SMTP is turned on.
                    delivery.status = "SKIPPED"
                    delivery.last_error = "Tin đã quá cũ để gửi email"
                    continue
                try:
                    server.send_message(_email_for(notice, recipient, settings.smtp_from_email))
                    delivery.status = "SENT"
                    delivery.sent_at = datetime.utcnow()
                    delivery.last_error = None
                    sent += 1
                except (OSError, smtplib.SMTPException) as exc:
                    delivery.status = "FAILED"
                    delivery.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            db.commit()
    except (OSError, smtplib.SMTPException) as exc:
        # A failed QUIT or a dropped connection must not turn mails already SENT back into FAILED (resend).
        for delivery in deliveries:
            if delivery.id in handled:
                continue
            delivery.attempts += 1
            delivery.status = "FAILED"
            delivery.last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        db.commit()
    return sent


def crawl_once(
    db: Session,
    settings: Settings,
    *,
    client_factory: Callable[[], DTDHPortalClient] | None = None,
    deliver_email: bool = True,
    scorer: Scorer | None = None,
) -> CrawlSummary:
    run = CrawlRun(status="RUNNING")
    db.add(run)
    db.commit()
    db.refresh(run)
    run_id = run.id
    initial_sync = (db.scalar(select(func.count(PortalNotice.id))) or 0) == 0
    try:
        factory = client_factory or (lambda: DTDHPortalClient(
            username=settings.portal_username,
            password=settings.portal_password,
            api_key=settings.dtdh_api_key.get_secret_value(),
            client_id=settings.dtdh_client_id,
            api_base_url=settings.dtdh_api_base_url,
            web_base_url=settings.dtdh_web_base_url,
            timeout_seconds=settings.dtdh_timeout_seconds,
        ))
        with factory() as client:
            candidates = [row for row in client.fetch_recent_public_notices(
                lookback_days=_lookback_days(db, settings),
            ) if row.category_id in MONITORED_CATEGORIES]
        inserted = 0
        queued = 0
        new_notices = []
        for candidate in sorted(candidates, key=lambda row: row.published_at):
            notice, is_new = _upsert_notice(db, candidate)
            if is_new:
                inserted += 1
                _link_duplicate(db, notice)
                db.flush()
                if notice.duplicate_of_id is None:
                    new_notices.append(notice)
        db.commit()
        try:
            active_scorer = scorer or _remote_scorer(settings)
        except (OSError, ValueError):
            active_scorer = None
        refresh_highlights(db, active_scorer)
        if not initial_sync or settings.notice_send_on_initial_sync:
            for notice in new_notices:
                queued += _queue_deliveries(db, notice)
            db.commit()
        sent = send_pending_deliveries(db, settings) if deliver_email else 0
        run = db.get(CrawlRun, run_id)
        run.status = "SUCCESS"
        run.fetched_count = len(candidates)
        run.inserted_count = inserted
        run.queued_email_count = queued
        run.sent_email_count = sent
        run.finished_at = datetime.utcnow()
        db.commit()
        return CrawlSummary(
            run_id=run_id,
            status="SUCCESS",
            fetched_count=len(candidates),
            inserted_count=inserted,
            queued_email_count=queued,
            sent_email_count=sent,
            initial_sync=initial_sync,
        )
    except Exception as exc:
        db.rollback()
        run = db.get(CrawlRun, run_id)
        run.status = "FAILED"
        run.error_message = f"{type(exc).__name__}: {str(exc)[:500]}"
        run.finished_at = datetime.utcnow()
        db.commit()
        raise
