from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents.advisor import _augment_execution_plan
from app.agents.planner_runtime import ExecutionPlan, PlanStep
from app.agents.session_store import session_store
from app.agents.tools import execute_tool
from app.core.database import Base
from app.schemas.api import ScheduleEntryIn
from app.services.schedule import (list_schedule, parse_pasted_schedule,
                                   query_schedule, replace_schedule,
                                   schedule_as_ics)


PASTED_SCHEDULE = """
| Tiết | Thứ 2<br>14/09/2026 | Thứ 3<br>15/09/2026 | Thứ 4<br>16/09/2026 | Thứ 5<br>17/09/2026 | Thứ 6<br>18/09/2026 | Thứ 7<br>19/09/2026 | Chủ nhật<br>20/09/2026 |
| - | - | - | - | - | - | - | - |
| 3 | | **Phòng: 305 C**<br>**Truyền thông đa phương tiện (COMP366)**<br>**Lớp: COMP366-K73CNTT.01_LT**<br>Tiết: 3-5<br>Giờ bắt đầu: 9:00<br>Số tiết: 3<br>GV: Nguyễn Thị Quỳnh Hoa<br>Email: hoantq@hnue.edu.vn | **Phòng: 305 C**<br>**Học máy (COMP373)**<br>**Lớp: COMP373-K73CNTT.01_LT**<br>Tiết: 3-5<br>Giờ bắt đầu: 9:00<br>Số tiết: 3<br>GV: Giang Thành Trung<br>Email: trunggt@haui.edu.vn | | | | |
| 6 | | | **Phòng: 115 C**<br>**Lịch sử Đảng Cộng sản Việt Nam (POLI204)**<br>**Lớp: POLI204-K75.11_LT**<br>Tiết: 6-7<br>Giờ bắt đầu: 13:00<br>Số tiết: 2<br>GV: Trần Thanh Hương<br>Email: huongtt@hnue.edu.vn | **Phòng: HT2 B**<br>**Chủ nghĩa xã hội khoa học (POLI106)**<br>**Lớp: POLI106-K75.03_LT**<br>Tiết: 6-7<br>Giờ bắt đầu: 13:00<br>Số tiết: 2<br>GV: Nguyễn Thị Hạnh<br>Email: hanhnt@hnue.edu.vn | | | |
"""


BROWSER_CLIPBOARD_SCHEDULE = """Tiết\tThứ 2
21/09/2026\tThứ 3
22/09/2026\tThứ 4
23/09/2026\tThứ 5
24/09/2026\tThứ 6
25/09/2026\tThứ 7
26/09/2026\tChủ nhật
27/09/2026
1\t\t\t\t\t\t\t
2\t\t\t\t\t\t\t
3\t\tPhòng: 305 C
Truyền thông đa phương tiện (COMP366)
Lớp: COMP366-K73CNTT.01\\_LT
Tiết: 3-5
Giờ bắt đầu: 9:00
Số tiết: 3
GV: Nguyễn Thị Quỳnh Hoa
Email: hoantq\\@hnue.edu.vn\tPhòng: 305 C
Học máy (COMP373)
Lớp: COMP373-K73CNTT.01\\_LT
Tiết: 3-5
Giờ bắt đầu: 9:00
Số tiết: 3
GV: Giang Thành Trung
Email: trunggt\\@haui.edu.vn\t\t\t\t
4\t\t\t\t\t\t\t
5\t\t\t\t\t\t\t
6\t\t\tPhòng: 115 C
Lịch sử Đảng Cộng sản Việt Nam (POLI204)
Lớp: POLI204-K75.11\\_LT
Tiết: 6-7
Giờ bắt đầu: 13:00
Số tiết: 2
GV: Trần Thanh Hương
Email: huongtt\\@hnue.edu.vn\tPhòng: HT2 B
Chủ nghĩa xã hội khoa học (POLI106)
Lớp: POLI106-K75.03\\_LT
Tiết: 6-7
Giờ bắt đầu: 13:00
Số tiết: 2
GV: Nguyễn Thị Hạnh
Email: hanhnt\\@hnue.edu.vn\t\t\t
7\t\t\t\t\t\t\t
"""


def memory_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return Session(engine)


def test_parse_hnue_pasted_schedule_extracts_only_non_empty_cells():
    rows, warnings = parse_pasted_schedule(PASTED_SCHEDULE)
    assert len(rows) == 4
    assert [(row.course_code, row.date.isoformat()) for row in rows] == [
        ("COMP366", "2026-09-15"),
        ("COMP373", "2026-09-16"),
        ("POLI204", "2026-09-16"),
        ("POLI106", "2026-09-17"),
    ]
    assert rows[0].room == "305 C"
    assert rows[0].class_code == "COMP366-K73CNTT.01_LT"
    assert rows[0].start_time.isoformat(timespec="minutes") == "09:00"
    assert rows[0].end_time.isoformat(timespec="minutes") == "11:50"
    assert any("ước tính" in warning for warning in warnings)


def test_parse_hnue_browser_clipboard_tsv_preserves_day_columns():
    rows, warnings = parse_pasted_schedule(BROWSER_CLIPBOARD_SCHEDULE)
    assert [(row.course_code, row.date.isoformat()) for row in rows] == [
        ("COMP366", "2026-09-22"),
        ("COMP373", "2026-09-23"),
        ("POLI204", "2026-09-23"),
        ("POLI106", "2026-09-24"),
    ]
    assert rows[0].class_code == "COMP366-K73CNTT.01_LT"
    assert rows[0].instructor_email == "hoantq@hnue.edu.vn"
    assert rows[2].period_start == 6 and rows[2].period_end == 7
    assert any("ước tính" in warning for warning in warnings)


def test_parse_hnue_browser_clipboard_accepts_literal_tab_entities():
    rows, _ = parse_pasted_schedule(BROWSER_CLIPBOARD_SCHEDULE.replace("\t", "&#x9;"))
    assert len(rows) == 4
    assert rows[-1].date.isoformat() == "2026-09-24"


def test_parse_hnue_browser_clipboard_recovers_missing_tabs_between_course_cells():
    pasted = BROWSER_CLIPBOARD_SCHEDULE.replace(
        "Email: hoantq\\@hnue.edu.vn\tPhòng: 305 C",
        "Email: hoantq\\@hnue.edu.vn\nPhòng: 305 C",
    ).replace(
        "Email: huongtt\\@hnue.edu.vn\tPhòng: HT2 B",
        "Email: huongtt\\@hnue.edu.vn\nPhòng: HT2 B",
    )

    rows, _ = parse_pasted_schedule(pasted)

    assert [(row.course_code, row.date.isoformat()) for row in rows] == [
        ("COMP366", "2026-09-22"),
        ("COMP373", "2026-09-23"),
        ("POLI204", "2026-09-23"),
        ("POLI106", "2026-09-24"),
    ]


def test_schedule_query_and_ics_reminders_are_deterministic():
    db = memory_db()
    try:
        parsed, _ = parse_pasted_schedule(PASTED_SCHEDULE)
        replace_schedule(db, "schedule-test-key", parsed)
        now = datetime(2026, 9, 19, 8, 0, tzinfo=ZoneInfo("Asia/Bangkok"))
        week = query_schedule(db, "schedule-test-key", "THIS_WEEK", now=now)
        wednesday = query_schedule(
            db, "schedule-test-key", "THIS_WEEK", weekday=2, now=now,
        )
        today = query_schedule(db, "schedule-test-key", "TODAY", now=now)
        assert week["count"] == 4
        assert wednesday["count"] == 2
        assert today["count"] == 0
        assert "Học máy" in wednesday["reminder_text"]

        ics = schedule_as_ics(db, "schedule-test-key")
        assert ics.count("BEGIN:VEVENT") == 4
        assert "TRIGGER:-P1D" in ics
        assert "TRIGGER:-PT1H" in ics
        assert "SUMMARY:Học máy - Phòng: 305 C" in ics
    finally:
        db.close()


def test_schedule_is_shared_across_chat_sessions_by_random_schedule_key():
    db = memory_db()
    try:
        shared_key = "browser-schedule-key-12345"
        first = f"chat-{uuid4().hex}"
        second = f"chat-{uuid4().hex}"
        session_store.create(first, schedule_key=shared_key)
        session_store.create(second, schedule_key=shared_key)
        parsed, _ = parse_pasted_schedule(PASTED_SCHEDULE)
        replace_schedule(db, shared_key, parsed)
        result, _ = execute_tool(
            name="get_class_schedule",
            arguments={"scope": "DATE", "target_date": "2026-09-16"},
            session_id=second,
            db=db,
            request_id="req-schedule",
            llm_only=True,
        )
        assert result["status"] == "OK"
        assert result["data"]["count"] == 2
        assert {row["course_code"] for row in result["data"]["classes"]} == {"COMP373", "POLI204"}
    finally:
        db.close()


def test_runtime_routes_short_relative_time_questions_to_schedule_tool():
    placeholder = PlanStep(id="model-step", tool="get_academic_status", arguments={}, depends_on=[])
    for question, expected_scope in (
        ("mai", "TOMORROW"),
        ("tuần này tôi có môn gì?", "THIS_WEEK"),
        ("Buổi học tiếp theo của tôi", "NEXT_CLASS"),
        ("Thứ 4 tuần này học môn gì?", "THIS_WEEK"),
    ):
        plan = _augment_execution_plan(question, ExecutionPlan(steps=[placeholder]))
        step = next(row for row in plan.steps if row.tool == "get_class_schedule")
        assert step.arguments["scope"] == expected_scope
    plan = _augment_execution_plan("Ngày 17/09/2026 học gì?", ExecutionPlan(steps=[placeholder]))
    step = next(row for row in plan.steps if row.tool == "get_class_schedule")
    assert step.arguments == {"scope": "DATE", "target_date": "2026-09-17"}


def test_ics_gives_parallel_classes_of_one_course_distinct_stable_uids():
    """16/11: the UID ignored class_code, so two allowed sections at the same time collapsed in a calendar."""
    import re as _re
    from datetime import date as _date, time as _time

    def entry(class_code):
        return ScheduleEntryIn(course_name="Tin học", course_code="COMP101", class_code=class_code,
                               date=_date(2026, 9, 21), start_time=_time(7, 0), end_time=_time(8, 40))

    def uids(rows):
        db = memory_db()
        try:
            replace_schedule(db, "ics-uid-key", rows)
            return _re.findall(r"UID:(\S+)", schedule_as_ics(db, "ics-uid-key"))
        finally:
            db.close()

    single = uids([entry("COMP101-A")])
    both = uids([entry("COMP101-A"), entry("COMP101-B")])
    assert len(both) == 2 and len(set(both)) == 2
    # The event imported before the fix keeps its UID, so re-importing does not duplicate it.
    assert single[0] in both
    assert uids([entry("COMP101-A"), entry("COMP101-B")]) == both
