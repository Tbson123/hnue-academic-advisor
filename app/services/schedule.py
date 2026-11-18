from __future__ import annotations

import hashlib
import html
import re
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models.entities import ClassScheduleEntry
from app.schemas.api import ScheduleEntryIn


LOCAL_TZ = ZoneInfo("Asia/Bangkok")
DATE_PATTERN = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
COURSE_PATTERN = re.compile(
    r"(?m)^\s*(.+?)\s*\(([A-Za-z]{2,}[A-Za-z0-9._-]*\d[A-Za-z0-9._-]*)\)\s*$",
)


def _clean_cell(value: str) -> str:
    value = re.sub(r"<br\s*/?>", "\n", value, flags=re.IGNORECASE)
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value).replace("**", "").replace("\\@", "@").replace("\\_", "_")
    return "\n".join(" ".join(line.split()) for line in value.splitlines() if line.strip())


def _field(text: str, label: str) -> str | None:
    match = re.search(rf"(?mi)^\s*{re.escape(label)}\s*:\s*(.+?)\s*$", text)
    return " ".join(match.group(1).split()) if match else None


def _estimated_end(start: time, periods: int) -> time:
    # HNUE paste does not expose an end time. Fifty minutes per period plus a
    # ten-minute transition is only a preview estimate and must remain editable.
    anchor = datetime.combine(date(2000, 1, 1), start)
    minutes = periods * 50 + max(0, periods - 1) * 10
    return (anchor + timedelta(minutes=minutes)).time().replace(second=0, microsecond=0)


def _entry_from_cell(
    raw_cell: str,
    class_date: date,
    warnings: list[str],
) -> ScheduleEntryIn | None:
    content = _clean_cell(raw_cell)
    course_match = COURSE_PATTERN.search(content)
    start_value = _field(content, "Giờ bắt đầu")
    period_value = _field(content, "Tiết")
    if not course_match or not start_value:
        warnings.append("Đã bỏ qua một ô vì thiếu tên/mã môn hoặc giờ bắt đầu")
        return None
    try:
        start_hour, start_minute = map(int, start_value.split(":", 1))
        start_time = time(start_hour, start_minute)
    except (TypeError, ValueError):
        warnings.append(f"{course_match.group(2)}: giờ bắt đầu không hợp lệ")
        return None
    period_match = re.search(r"(\d+)\s*[-–]\s*(\d+)", period_value or "")
    period_start = int(period_match.group(1)) if period_match else None
    period_end = int(period_match.group(2)) if period_match else None
    count_value = _field(content, "Số tiết")
    periods = int(count_value) if count_value and count_value.isdigit() else (
        period_end - period_start + 1 if period_start and period_end else 1
    )
    return ScheduleEntryIn(
        course_name=" ".join(course_match.group(1).split()),
        course_code=course_match.group(2),
        class_code=_field(content, "Lớp"),
        room=_field(content, "Phòng"),
        instructor=_field(content, "GV"),
        instructor_email=_field(content, "Email"),
        date=class_date,
        start_time=start_time,
        end_time=_estimated_end(start_time, periods),
        period_start=period_start,
        period_end=period_end,
        source="PASTE",
    )


def _parse_markdown_schedule(
    text: str,
    dates: list[date],
    warnings: list[str],
) -> list[ScheduleEntryIn]:
    entries: list[ScheduleEntryIn] = []
    for raw_line in text.splitlines():
        if "Phòng:" not in raw_line and "Phòng :" not in raw_line:
            continue
        raw_cells = raw_line.strip().strip("|").split("|")
        for cell_index, raw_cell in enumerate(raw_cells):
            if "Phòng:" not in raw_cell and "Phòng :" not in raw_cell:
                continue
            content = _clean_cell(raw_cell)
            cell_date_match = DATE_PATTERN.search(content)
            if cell_date_match:
                day, month, year = map(int, cell_date_match.groups())
                class_date = date(year, month, day)
            else:
                # Markdown tables contain a leading period-number column, then Mon..Sun.
                day_index = cell_index - 1
                if not 0 <= day_index < len(dates):
                    course_match = COURSE_PATTERN.search(content)
                    code = course_match.group(2) if course_match else "Ô lịch"
                    warnings.append(f"{code}: không xác định được cột ngày học")
                    continue
                class_date = dates[day_index]
            entry = _entry_from_cell(raw_cell, class_date, warnings)
            if entry is not None:
                entries.append(entry)
    return entries


def _parse_browser_tsv_schedule(
    text: str,
    dates: list[date],
    warnings: list[str],
) -> list[ScheduleEntryIn]:
    """Parse HTML-table clipboard text whose cell line breaks split TSV rows."""
    decoded = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    entries: list[ScheduleEntryIn] = []
    period_rows = re.finditer(
        r"(?ms)^\s*(?P<period>\d{1,2})\t(?P<body>.*?)(?=^\s*\d{1,2}\t|\Z)",
        decoded,
    )
    for row_match in period_rows:
        # The first tab follows the period-number column. Each remaining TSV
        # cell maps directly to Monday..Sunday, including empty cells.
        for day_index, raw_cell in enumerate(row_match.group("body").split("\t")):
            if "Phòng:" not in raw_cell and "Phòng :" not in raw_cell:
                continue
            if not 0 <= day_index < len(dates):
                warnings.append("Đã bỏ qua một ô nằm ngoài bảy cột ngày học")
                continue
            blocks = [
                block for block in re.split(r"(?mi)(?=^\s*Phòng\s*:)", raw_cell)
                if "Phòng:" in block or "Phòng :" in block
            ]
            for block_offset, block in enumerate(blocks):
                # Chrome can omit the tab between adjacent table cells when
                # their contents contain line breaks. Such blocks still
                # represent consecutive weekday columns in the same period row.
                block_day_index = day_index + block_offset
                if block_day_index >= len(dates):
                    warnings.append("Đã bỏ qua một ô nằm ngoài bảy cột ngày học")
                    continue
                entry = _entry_from_cell(block, dates[block_day_index], warnings)
                if entry is not None:
                    entries.append(entry)
    return entries


def parse_pasted_schedule(text: str) -> tuple[list[ScheduleEntryIn], list[str]]:
    decoded = html.unescape(text)
    dates = [date(int(year), int(month), int(day)) for day, month, year in DATE_PATTERN.findall(decoded)]
    dates = list(dict.fromkeys(dates))
    if not dates:
        raise ValueError("Không tìm thấy ngày học dạng dd/mm/yyyy trong dữ liệu đã dán")

    warnings: list[str] = []
    entries = (_parse_markdown_schedule(decoded, dates, warnings)
               if "|" in decoded else _parse_browser_tsv_schedule(decoded, dates, warnings))
    if not entries:
        raise ValueError("Không đọc được ca học nào; hãy copy cả hàng tiêu đề ngày và các ô có môn học")
    warnings.append(
        "Giờ kết thúc được ước tính từ số tiết (50 phút/tiết, nghỉ 10 phút); hãy kiểm tra trước khi lưu"
    )
    entries.sort(key=lambda row: (row.date, row.start_time, row.course_code))
    return entries, list(dict.fromkeys(warnings))


def _to_utc_naive(day: date, value: time) -> datetime:
    return datetime.combine(day, value, LOCAL_TZ).astimezone(UTC).replace(tzinfo=None)


def _to_local(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC).astimezone(LOCAL_TZ)


def replace_schedule(
    db: Session,
    owner_key: str,
    entries: list[ScheduleEntryIn],
) -> list[ClassScheduleEntry]:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", owner_key):
        raise ValueError("Khóa lịch học không hợp lệ")
    unique: set[tuple[str, str | None, datetime]] = set()
    rows: list[ClassScheduleEntry] = []
    for entry in entries:
        starts_at = _to_utc_naive(entry.date, entry.start_time)
        key = (entry.course_code, entry.class_code, starts_at)
        if key in unique:
            raise ValueError(f"Lịch bị trùng: {entry.course_code} lúc {entry.start_time.strftime('%H:%M')}")
        unique.add(key)
        rows.append(ClassScheduleEntry(
            owner_key=owner_key,
            course_name=entry.course_name.strip(),
            course_code=entry.course_code,
            class_code=entry.class_code,
            room=entry.room,
            instructor=entry.instructor,
            instructor_email=entry.instructor_email,
            starts_at=starts_at,
            ends_at=_to_utc_naive(entry.date, entry.end_time),
            period_start=entry.period_start,
            period_end=entry.period_end,
            source=entry.source,
        ))
    db.execute(delete(ClassScheduleEntry).where(ClassScheduleEntry.owner_key == owner_key))
    db.add_all(rows)
    db.commit()
    for row in rows:
        db.refresh(row)
    return rows


def serialize_entry(row: ClassScheduleEntry) -> dict:
    start = _to_local(row.starts_at)
    end = _to_local(row.ends_at)
    return {
        "id": row.id,
        "course_name": row.course_name,
        "course_code": row.course_code,
        "class_code": row.class_code,
        "room": row.room,
        "instructor": row.instructor,
        "instructor_email": row.instructor_email,
        "date": start.date().isoformat(),
        "start_time": start.strftime("%H:%M"),
        "end_time": end.strftime("%H:%M"),
        "period_start": row.period_start,
        "period_end": row.period_end,
        "source": row.source,
        "starts_at": start.isoformat(),
        "ends_at": end.isoformat(),
    }


def list_schedule(db: Session, owner_key: str) -> list[dict]:
    rows = list(db.scalars(select(ClassScheduleEntry).where(
        ClassScheduleEntry.owner_key == owner_key,
    ).order_by(ClassScheduleEntry.starts_at, ClassScheduleEntry.course_code, ClassScheduleEntry.class_code)))
    return [serialize_entry(row) for row in rows]


def query_schedule(
    db: Session,
    owner_key: str,
    scope: str,
    *,
    target_date: date | None = None,
    weekday: int | None = None,
    now: datetime | None = None,
) -> dict:
    local_now = now.astimezone(LOCAL_TZ) if now and now.tzinfo else (
        now.replace(tzinfo=LOCAL_TZ) if now else datetime.now(LOCAL_TZ)
    )
    today = local_now.date()
    normalized_scope = scope.upper()
    if normalized_scope == "TODAY":
        start_day, end_day = today, today + timedelta(days=1)
    elif normalized_scope == "TOMORROW":
        start_day, end_day = today + timedelta(days=1), today + timedelta(days=2)
    elif normalized_scope in {"THIS_WEEK", "NEXT_WEEK"}:
        monday = today - timedelta(days=today.weekday())
        if normalized_scope == "NEXT_WEEK":
            monday += timedelta(days=7)
        start_day, end_day = monday, monday + timedelta(days=7)
    elif normalized_scope == "DATE":
        if target_date is None:
            raise ValueError("DATE cần target_date")
        start_day, end_day = target_date, target_date + timedelta(days=1)
    elif normalized_scope == "ALL":
        rows = list_schedule(db, owner_key)
        return _query_payload(normalized_scope, rows, None, None)
    elif normalized_scope == "NEXT_CLASS":
        threshold = local_now.astimezone(UTC).replace(tzinfo=None)
        row = db.scalar(select(ClassScheduleEntry).where(
            ClassScheduleEntry.owner_key == owner_key,
            ClassScheduleEntry.starts_at >= threshold,
        ).order_by(ClassScheduleEntry.starts_at))
        rows = [serialize_entry(row)] if row else []
        return _query_payload(normalized_scope, rows, local_now.date(), None)
    else:
        raise ValueError(f"Scope lịch học không hỗ trợ: {scope}")

    start_utc = _to_utc_naive(start_day, time.min)
    end_utc = _to_utc_naive(end_day, time.min)
    query = select(ClassScheduleEntry).where(
        ClassScheduleEntry.owner_key == owner_key,
        ClassScheduleEntry.starts_at >= start_utc,
        ClassScheduleEntry.starts_at < end_utc,
    ).order_by(ClassScheduleEntry.starts_at)
    rows = [serialize_entry(row) for row in db.scalars(query)]
    if weekday is not None:
        rows = [row for row in rows if date.fromisoformat(row["date"]).weekday() == weekday]
    return _query_payload(normalized_scope, rows, start_day, end_day - timedelta(days=1))


def _query_payload(scope: str, rows: list[dict], start_day: date | None, end_day: date | None) -> dict:
    lines = [
        f"{_weekday_vi(date.fromisoformat(row['date']).weekday())} {date.fromisoformat(row['date']).strftime('%d/%m')}: "
        f"{row['course_name']} ({row['course_code']}), {row['start_time']}–{row['end_time']}, "
        f"phòng {row['room'] or 'chưa rõ'}"
        for row in rows
    ]
    return {
        "scope": scope,
        "timezone": "Asia/Bangkok",
        "range_start": start_day.isoformat() if start_day else None,
        "range_end": end_day.isoformat() if end_day else None,
        "count": len(rows),
        "classes": rows,
        "reminder_text": "Không có lịch học trong khoảng này." if not lines else "\n".join(lines),
    }


def _weekday_vi(value: int) -> str:
    return ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"][value]


def schedule_as_ics(db: Session, owner_key: str) -> str:
    rows = list_schedule(db, owner_key)
    now_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    def escape(value: str | None) -> str:
        return (value or "").replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")

    used_uids: set[str] = set()
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//HNUE Academic Advisor//Schedule//VI", "CALSCALE:GREGORIAN"]
    for row in rows:
        start = datetime.fromisoformat(row["starts_at"])
        end = datetime.fromisoformat(row["ends_at"])
        uid_source = f"{owner_key}:{row['course_code']}:{row['starts_at']}"
        uid = hashlib.sha256(uid_source.encode()).hexdigest()[:24] + "@hnue-advisor"
        if uid in used_uids:
            uid_source += f":{row.get('class_code') or ''}"  # class_code is part of the entry's unique key
            uid = hashlib.sha256(uid_source.encode()).hexdigest()[:24] + "@hnue-advisor"
        used_uids.add(uid)
        description = "\n".join(filter(None, [
            f"Mã lớp: {row['class_code']}" if row.get("class_code") else None,
            f"Giảng viên: {row['instructor']}" if row.get("instructor") else None,
            f"Email: {row['instructor_email']}" if row.get("instructor_email") else None,
            f"Tiết: {row['period_start']}-{row['period_end']}" if row.get("period_start") else None,
        ]))
        lines.extend([
            "BEGIN:VEVENT", f"UID:{uid}", f"DTSTAMP:{now_stamp}",
            f"DTSTART:{start.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}",
            f"DTEND:{end.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}",
            f"SUMMARY:{escape(row['course_name'])} - Phòng: {escape(row.get('room') or 'Chưa rõ')}",
            f"LOCATION:{escape(row.get('room'))}", f"DESCRIPTION:{escape(description)}",
            "BEGIN:VALARM", "TRIGGER:-P1D", "ACTION:DISPLAY", "DESCRIPTION:Nhắc lịch học trước 1 ngày", "END:VALARM",
            "BEGIN:VALARM", "TRIGGER:-PT1H", "ACTION:DISPLAY", "DESCRIPTION:Nhắc lịch học trước 1 giờ", "END:VALARM",
            "END:VEVENT",
        ])
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
