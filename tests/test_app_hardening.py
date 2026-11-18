"""Defects found in the 18/11/2026 review: subscriptions, quota holes, sessions and password guessing."""
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings, get_settings
from app.models.entities import AppUser, ChatUsageEvent, NoticeDelivery, NotificationRecipient, PortalNotice
from app.schemas.api import AdvisorResponse
from app.services.google_identity import GoogleIdentity
from app.services.login_throttle import MAX_FAILURES, WINDOW_SECONDS, LoginThrottle
from tests.test_api import TestSessionLocal, api_client

OWNER_EMAIL = "stu900000044@hnue.edu.vn"  # the fixture account's address
STUDENT_EMAIL = "stu900000001@hnue.edu.vn"
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def _google(monkeypatch, email=STUDENT_EMAIL, subject="real-student"):
    from app.api import notifications as notification_api
    monkeypatch.setattr(notification_api, "get_settings", lambda: SimpleNamespace(
        google_oauth_client_id="test.apps.googleusercontent.com", app_session_hours=12,
        chat_turn_limit=50, chat_turn_limit_external=5, chat_quota_window_hours=24))
    monkeypatch.setattr(notification_api, "verify_google_identity", lambda credential, client_id: GoogleIdentity(
        subject=subject, email=email, full_name="Sinh viên thật"))


def _answers(monkeypatch, status):
    from app.agents import advisor

    async def answer(message, _context, _db, session_id, **_kwargs):
        return AdvisorResponse(status=status, intent="test", summary="Trả lời", request_id=f"req_{uuid4().hex[:12]}",
                               session_id=session_id)
    monkeypatch.setattr(advisor, "answer", answer)


def _limit(monkeypatch, value):
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", value)
    monkeypatch.setattr(settings, "chat_quota_window_hours", 24)


async def _new_session(client):
    session_id = f"hardening_{uuid4().hex[:12]}"
    assert (await client.post("/api/advisor/sessions", json={"session_id": session_id})).status_code == 200
    return session_id


@pytest.mark.asyncio
async def test_nobody_can_subscribe_or_lock_out_another_students_address(monkeypatch):
    _google(monkeypatch)
    async with api_client() as client:
        refused = await client.post("/api/notification-recipients", json={"email": STUDENT_EMAIL})
        assert refused.status_code == 403
        with TestSessionLocal() as db:
            assert db.scalar(select(NotificationRecipient).where(NotificationRecipient.email == STUDENT_EMAIL)) is None


@pytest.mark.asyncio
async def test_google_sign_in_takes_back_a_subscription_held_by_another_account(monkeypatch):
    """Rows created before the rule above, or by registering with an unverified address, must not block the owner."""
    _google(monkeypatch)
    async with api_client() as client:
        with TestSessionLocal() as db:
            squatter = db.scalar(select(AppUser).where(AppUser.username == "student_test"))
            db.add(NotificationRecipient(owner_user_id=squatter.id, email=STUDENT_EMAIL, student_id="900000001"))
            db.commit()
            squatter_id = squatter.id
        client.headers.pop("Authorization")
        signed_in = await client.post("/api/auth/google", json={"credential": "x" * 100})
        assert signed_in.status_code == 200, signed_in.text
        with TestSessionLocal() as db:
            row = db.scalar(select(NotificationRecipient).where(NotificationRecipient.email == STUDENT_EMAIL))
            assert row.owner_user_id == signed_in.json()["user"]["id"] != squatter_id and row.is_active


@pytest.mark.asyncio
async def test_registering_an_already_subscribed_address_still_succeeds_once():
    async with api_client() as client:
        with TestSessionLocal() as db:
            owner = db.scalar(select(AppUser).where(AppUser.username == "student_test"))
            db.add(NotificationRecipient(owner_user_id=owner.id, email=STUDENT_EMAIL, student_id="900000001"))
            db.commit()
        client.headers.pop("Authorization")
        created = await client.post("/api/auth/register", json={
            "full_name": "Sinh viên", "username": "sv_moi", "email": STUDENT_EMAIL, "password": "valid-password-123"})
        assert created.status_code == 201, created.text
        assert "token" in created.json()


@pytest.mark.asyncio
async def test_own_address_can_still_be_subscribed_again():
    async with api_client() as client:
        current = (await client.get("/api/notification-recipients")).json()
        assert current["email_delivery_enabled"] is False
        await client.delete(f"/api/notification-recipients/{current['items'][0]['id']}")
        again = await client.post("/api/notification-recipients", json={"email": OWNER_EMAIL.upper()})
        assert again.status_code == 201, again.text


@pytest.mark.asyncio
async def test_system_failures_give_the_turn_back_but_cancelled_turns_do_not(monkeypatch):
    _limit(monkeypatch, 2)
    async with api_client() as client:
        session_id = await _new_session(client)
        for status in ("ERROR", "AI_UNAVAILABLE"):
            _answers(monkeypatch, status)
            assert (await client.post("/api/advisor/chat", json={"message": "Hỏi", "session_id": session_id})).status_code == 200
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["used"], usage["remaining"]) == (0, 2)
        for status in ("OK", "CANCELLED"):
            _answers(monkeypatch, status)
            assert (await client.post("/api/advisor/chat", json={"message": "Hỏi", "session_id": session_id})).status_code == 200
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["used"], usage["remaining"]) == (2, 0)
        blocked = await client.post("/api/advisor/chat", json={"message": "Hỏi", "session_id": session_id})
        assert blocked.status_code == 429 and "hết 2 lượt hỏi" in blocked.json()["detail"]


@pytest.mark.asyncio
async def test_repeated_failures_stop_at_the_attempt_cap(monkeypatch):
    _limit(monkeypatch, 2)
    _answers(monkeypatch, "ERROR")
    async with api_client() as client:
        session_id = await _new_session(client)
        for _ in range(6):
            assert (await client.post("/api/advisor/chat", json={"message": "Hỏi", "session_id": session_id})).status_code == 200
        capped = await client.post("/api/advisor/chat", json={"message": "Hỏi", "session_id": session_id})
        assert capped.status_code == 429 and "thử lại quá nhiều lần" in capped.json()["detail"]
        assert int(capped.headers["Retry-After"]) > 0


@pytest.mark.asyncio
async def test_schedule_image_spends_a_turn_and_respects_the_quota(monkeypatch):
    import app.services.schedule_vision as vision
    calls = []

    async def read_image(content, content_type, settings):
        calls.append(content_type)
        return [], []
    monkeypatch.setattr(vision, "extract_schedule_image", read_image)
    _limit(monkeypatch, 2)
    async with api_client() as client:
        session_id = await _new_session(client)
        send = lambda: client.post("/api/advisor/schedule/preview-image", data={"session_id": session_id},
                                   files={"file": ("lich.png", PNG, "image/png")})
        assert [(await send()).status_code for _ in range(2)] == [200, 200]
        blocked = await send()
        assert blocked.status_code == 429 and len(calls) == 2
        with TestSessionLocal() as db:
            assert [row.status for row in db.scalars(select(ChatUsageEvent))] == ["OK", "OK"]


@pytest.mark.asyncio
async def test_unreadable_schedule_image_does_not_spend_a_turn(monkeypatch):
    import app.services.schedule_vision as vision

    async def read_image(content, content_type, settings):
        raise RuntimeError("Dịch vụ đọc ảnh chưa sẵn sàng")
    monkeypatch.setattr(vision, "extract_schedule_image", read_image)
    _limit(monkeypatch, 2)
    async with api_client() as client:
        session_id = await _new_session(client)
        failed = await client.post("/api/advisor/schedule/preview-image", data={"session_id": session_id},
                                   files={"file": ("lich.png", PNG, "image/png")})
        assert failed.status_code == 503
        assert (await client.get("/api/advisor/usage")).json()["used"] == 0


@pytest.mark.asyncio
async def test_changing_the_password_signs_out_other_sessions_only():
    async with api_client() as client:
        other_session = client.headers["Authorization"]
        login = await client.post("/api/auth/login", json={"username": "student_test", "password": "test-password-123"})
        client.headers["Authorization"] = f"Bearer {login.json()['token']}"
        changed = await client.post("/api/auth/change-password", json={
            "current_password": "test-password-123", "new_password": "another-password-456"})
        assert changed.status_code == 204, changed.text
        assert (await client.get("/api/auth/me")).status_code == 200
        client.headers["Authorization"] = other_session
        assert (await client.get("/api/auth/me")).status_code == 401


@pytest.mark.asyncio
async def test_login_pauses_after_repeated_wrong_passwords_and_correct_login_resets():
    async with api_client() as client:
        wrong = {"username": "student_test", "password": "wrong-password-000"}
        right = {"username": "student_test", "password": "test-password-123"}
        for _ in range(MAX_FAILURES - 1):
            assert (await client.post("/api/auth/login", json=wrong)).status_code == 401
        assert (await client.post("/api/auth/login", json=right)).status_code == 200
        for _ in range(MAX_FAILURES):
            assert (await client.post("/api/auth/login", json=wrong)).status_code == 401
        paused = await client.post("/api/auth/login", json={**right, "username": " STUDENT_TEST "})
        assert paused.status_code == 429 and int(paused.headers["Retry-After"]) > 0


def test_login_pause_ends_when_the_window_passes():
    now = [0.0]
    throttle = LoginThrottle(clock=lambda: now[0])
    for _ in range(MAX_FAILURES):
        throttle.record_failure("sv")
    assert throttle.retry_after("sv") == WINDOW_SECONDS
    now[0] = WINDOW_SECONDS + 1
    assert throttle.retry_after("sv") == 0


def test_mail_queued_long_ago_is_skipped_when_smtp_is_finally_enabled(monkeypatch):
    import smtplib

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from app.core.database import Base
    from app.services.notifications import send_pending_deliveries

    sent = []

    class FakeSMTP:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def send_message(self, message): sent.append(message["Subject"])

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = AppUser(username="sv", password_hash="x", role="USER")
        db.add(user)
        db.flush()
        recipient = NotificationRecipient(owner_user_id=user.id, email=OWNER_EMAIL, student_id="900000044")
        notice = PortalNotice(source="DTDH", external_id="1", title="Tin", published_at=datetime.utcnow(),
                              source_url="https://dtdh.hnue.edu.vn/11/1", payload_hash="h")
        db.add_all([recipient, notice])
        db.flush()
        old = NoticeDelivery(notice_id=notice.id, recipient_id=recipient.id, status="PENDING", attempts=0,
                             created_at=datetime.utcnow() - timedelta(days=8))
        db.add(old)
        db.commit()
        settings = Settings(smtp_host="smtp.test", smtp_from_email="advisor@test", smtp_ssl=False, smtp_starttls=False)
        assert send_pending_deliveries(db, settings) == 0
        assert old.status == "SKIPPED" and sent == []
