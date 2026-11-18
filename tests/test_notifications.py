from datetime import datetime, timedelta

import httpx
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.core.database import Base
from app.integrations.dtdh_portal import DTDHPortalClient, PortalNoticeCandidate
from app.models.entities import CrawlRun, NoticeDelivery, PortalNotice
from app.services.auth import authenticate_user, create_user, issue_session, user_for_token
from app.services.notifications import add_recipient, crawl_once, seconds_until_due, validate_student_email


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)


def test_student_email_validation_is_strict_and_extracts_id():
    assert validate_student_email(" STU900000044@HNUE.EDU.VN ") == (
        "stu900000044@hnue.edu.vn",
        "900000044",
    )
    for invalid in (
        "900000044@hnue.edu.vn",
        "stuabc@hnue.edu.vn",
        "stu900000044@gmail.com",
        "stu735@hnue.edu.vn",
    ):
        with pytest.raises(ValueError, match=r"stu\[ID\]"):
            validate_student_email(invalid)


def test_password_and_opaque_session_authentication(db):
    user = create_user(
        db,
        "Student-One",
        "a-strong-password",
        "USER",
        full_name="Nguyễn Văn An",
        email="stu900000044@hnue.edu.vn",
        student_id="900000044",
    )
    assert user.password_hash != "a-strong-password"
    assert user.full_name == "Nguyễn Văn An"
    assert user.student_id == "900000044"
    assert authenticate_user(db, "student-one", "a-strong-password") == user
    assert authenticate_user(db, "stu900000044@hnue.edu.vn", "a-strong-password") == user
    assert authenticate_user(db, "student-one", "wrong-password") is None

    token, stored_session = issue_session(db, user, 12)
    assert token not in stored_session.token_hash
    assert user_for_token(db, token) == user


def test_portal_client_logs_in_filters_age_and_strips_unsafe_html():
    now = datetime(2026, 9, 19, 9, 0, 0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert request.headers["apikey"] == "public-browser-key"
        if request.url.path.endswith("/authenticate/authpsc"):
            return httpx.Response(200, json={"Token": "short-lived-token"})
        assert request.headers["authorization"] == "Bearer short-lived-token"
        return httpx.Response(200, json={"tbTinTuc": [
            {
                "MaTin": 901,
                "TieuDe": "  Lịch đăng ký học phần  ",
                "MoTa": "<p>Mở từ ngày 20/09.</p>",
                "NoiDung": (
                    "<script>doBadThing()</script><p>Nội dung chính</p>"
                    "<img src='data:image/png;base64,TOO-LARGE'>"
                    "<a href='https://example.edu/file.pdf'>Tệp đính kèm</a>"
                ),
                "MaNhomTin": 7,
                "TenNhomTin": "Thông báo",
                "UpdateDate": "2026-09-18T10:00:00",
            },
            {
                "MaTin": 800,
                "TieuDe": "Tin cũ",
                "MoTa": "",
                "NoiDung": "Tin cũ hơn một tháng",
                "MaNhomTin": 7,
                "TenNhomTin": "Thông báo",
                "UpdateDate": "2026-07-01T10:00:00",
            },
        ]})

    client = DTDHPortalClient(
        username="student",
        password="secret",
        api_key="public-browser-key",
        transport=httpx.MockTransport(handler),
    )
    try:
        rows = client.fetch_recent_public_notices(lookback_days=30, now=now)
    finally:
        client.close()

    assert calls == ["/api/authenticate/authpsc", "/api/guest/GetTinTucHienThi"]
    assert len(rows) == 1
    assert rows[0].external_id == "901"
    assert rows[0].title == "Lịch đăng ký học phần"
    assert "doBadThing" not in rows[0].body_text
    assert "base64" not in rows[0].body_text
    assert rows[0].links == ["https://example.edu/file.pdf"]


class _FakePortal:
    def __init__(self, rows: list[PortalNoticeCandidate]):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def fetch_recent_public_notices(self, **_):
        return self.rows


def _candidate(external_id: str, title: str) -> PortalNoticeCandidate:
    return PortalNoticeCandidate(
        source="DTDH_PUBLIC",
        external_id=external_id,
        category="Thông báo",
        title=title,
        summary="Mô tả ngắn",
        body_text="Nội dung",
        source_url=f"https://dtdh.hnue.edu.vn/7/{external_id}",
        links=[],
        published_at=datetime.utcnow() - timedelta(hours=1),
        payload_hash=f"hash-{external_id}",
        category_id=11,
    )


def test_crawl_is_idempotent_and_does_not_email_historical_initial_sync(db):
    user = create_user(db, "student", "a-strong-password", "USER")
    add_recipient(db, user.id, "stu900000044@hnue.edu.vn")
    settings = Settings(
        _env_file=None,
        database_url="sqlite:///:memory:",
        notice_send_on_initial_sync=False,
    )
    first_rows = [_candidate("1", "Thông báo có sẵn")]

    first = crawl_once(
        db,
        settings,
        client_factory=lambda: _FakePortal(first_rows),
        deliver_email=False,
    )
    second = crawl_once(
        db,
        settings,
        client_factory=lambda: _FakePortal(first_rows),
        deliver_email=False,
    )
    third = crawl_once(
        db,
        settings,
        client_factory=lambda: _FakePortal([*first_rows, _candidate("2", "Thông báo mới")]),
        deliver_email=False,
    )

    assert (first.inserted_count, first.queued_email_count, first.initial_sync) == (1, 0, True)
    assert (second.inserted_count, second.queued_email_count) == (0, 0)
    assert (third.inserted_count, third.queued_email_count, third.initial_sync) == (1, 1, False)
    assert db.scalar(select(func.count(PortalNotice.id))) == 2
    assert db.scalar(select(func.count(NoticeDelivery.id))) == 1


def _category_notice(external_id, title, category_id, body="Nội dung", hours=1):
    candidate = _candidate(external_id, title)
    return PortalNoticeCandidate(**{**candidate.model_dump(), "category_id": category_id, "body_text": body,
                                    "published_at": datetime.utcnow() - timedelta(hours=hours)})


def _settings():
    return Settings(notice_send_on_initial_sync=False, knowledge_inference_url=None)


def test_crawl_keeps_three_categories_and_merges_a_cross_posted_document(db):
    rows = [_category_notice("1", "Quy định A", 11, hours=2), _category_notice("2", "  quy định a ", 1013, hours=1),
            _category_notice("3", "Lịch học phí", 1014), _category_notice("4", "Mẫu đơn", 1018)]
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal(rows), deliver_email=False)
    stored = {row.external_id: row for row in db.scalars(select(PortalNotice))}
    assert set(stored) == {"1", "2", "3"}
    assert stored["2"].duplicate_of_id == stored["1"].id
    assert stored["1"].label == "Quy chế - quy định"
    assert stored["3"].label == "Học phí - học bổng"


def test_same_title_outside_duplicate_window_stays_separate(db):
    rows = [_category_notice("1", "Lịch thi", 11, hours=24 * 20), _category_notice("2", "Lịch thi", 11)]
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal(rows), deliver_email=False)
    assert db.scalar(select(func.count(PortalNotice.id)).where(PortalNotice.duplicate_of_id.is_not(None))) == 0


def test_cross_posted_document_is_emailed_once(db):
    user = create_user(db, "student", "a-strong-password", "USER")
    add_recipient(db, user.id, "stu900000044@hnue.edu.vn")
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal([_category_notice("0", "Cũ", 11)]), deliver_email=False)
    rows = [_category_notice("1", "Quy định A", 11), _category_notice("2", "Quy định A", 1013)]
    summary = crawl_once(db, _settings(), client_factory=lambda: _FakePortal(rows), deliver_email=False)
    assert summary.queued_email_count == 1


def test_changed_notice_recomputes_highlights(db):
    first = _category_notice("1", "Lịch thi", 11, body="Sinh viên xem lịch thi tại trang đào tạo của trường.")
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal([first]), deliver_email=False)
    row = db.scalar(select(PortalNotice))
    assert row.highlight_mode == "SHOW_AS_IS"
    changed = PortalNoticeCandidate(**{**first.model_dump(), "body_text": "[Thông tin chi tiết]", "payload_hash": "new"})
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal([changed]), deliver_email=False)
    db.refresh(row)
    assert row.highlight_mode == "TITLE_ONLY" and row.highlights == []


def test_model_failure_keeps_notice_pending_with_excerpt(db):
    body = "\n".join(f"Câu số {i} nói về một nội dung đủ dài của thông báo." for i in range(6))
    def broken(_query, _texts):
        raise RuntimeError("down")
    summary = crawl_once(db, _settings(), client_factory=lambda: _FakePortal([_category_notice("1", "Lịch thi", 11, body=body)]),
                         deliver_email=False, scorer=broken)
    row = db.scalar(select(PortalNotice))
    assert summary.status == "SUCCESS"
    assert row.highlight_mode == "PENDING"
    crawl_once(db, _settings(), client_factory=lambda: _FakePortal([]), deliver_email=False,
               scorer=lambda _q, texts: [float(i) for i, _ in enumerate(texts)])
    db.refresh(row)
    assert row.highlight_mode == "RERANKED" and len(row.highlights) == 3


def test_schedule_follows_last_success(db):
    settings = Settings(notice_crawl_interval_minutes=1440)
    now = datetime(2026, 11, 2, 12)
    assert seconds_until_due(db, settings, now) == 0
    db.add(CrawlRun(status="SUCCESS", finished_at=now - timedelta(hours=1)))
    db.add(CrawlRun(status="FAILED", finished_at=now))
    db.commit()
    assert seconds_until_due(db, settings, now) == 23 * 3600
    assert seconds_until_due(db, settings, now + timedelta(days=2)) == 0


def test_malformed_update_date_skips_that_notice_instead_of_failing_the_crawl():
    """16/11: a non-ISO UpdateDate raised ValueError past the caller's DTDHProtocolError guard."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/authenticate/authpsc"):
            return httpx.Response(200, json={"Token": "t"})
        return httpx.Response(200, json={"tbTinTuc": [
            {"MaTin": 1, "TieuDe": "Ngày sai định dạng", "NoiDung": "x", "MaNhomTin": 11, "UpdateDate": "18/09/2026"},
            {"MaTin": 2, "TieuDe": "Tin hợp lệ", "NoiDung": "y", "MaNhomTin": 11, "UpdateDate": "2026-09-18T10:00:00"},
        ]})

    client = DTDHPortalClient(username="u", password="p", api_key="k", transport=httpx.MockTransport(handler))
    try:
        rows = client.fetch_recent_public_notices(lookback_days=30, now=datetime(2026, 9, 19, 9, 0, 0))
    finally:
        client.close()
    assert [row.external_id for row in rows] == ["2"]


class _QuitFailsSMTP:
    """Sends fine, then QUIT is rejected — smtplib raises that from the `with` exit, after the batch commit."""
    sent: list = []

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        import smtplib
        raise smtplib.SMTPResponseException(421, b"closing")

    def send_message(self, message):
        self.sent.append(message["To"])


def test_smtp_failure_after_sending_does_not_mark_sent_mail_failed(db, monkeypatch):
    import smtplib
    from app.services.notifications import send_pending_deliveries

    user = create_user(db, "student", "a-strong-password", "USER")
    recipient = add_recipient(db, user.id, "stu900000044@hnue.edu.vn")
    notice = PortalNotice(source="DTDH", external_id="1", title="Tin", published_at=datetime.utcnow(),
                          source_url="https://dtdh.hnue.edu.vn/11/1", payload_hash="h")
    db.add(notice)
    db.flush()
    db.add(NoticeDelivery(notice_id=notice.id, recipient_id=recipient.id, status="PENDING", attempts=0))
    db.commit()
    monkeypatch.setattr(smtplib, "SMTP", _QuitFailsSMTP)
    settings = Settings(smtp_host="smtp.test", smtp_from_email="advisor@test", smtp_ssl=False, smtp_starttls=False)

    assert send_pending_deliveries(db, settings) == 1
    delivery = db.scalar(select(NoticeDelivery))
    assert (delivery.status, delivery.attempts, delivery.last_error) == ("SENT", 1, None)
    # Nothing left to resend on the next worker pass.
    assert send_pending_deliveries(db, settings) == 0 and _QuitFailsSMTP.sent == ["stu900000044@hnue.edu.vn"]
