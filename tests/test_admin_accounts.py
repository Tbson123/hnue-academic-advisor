"""Administrators manage accounts: find, lock, sign out and reset passwords, with guards on what they can touch."""
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.models.entities import AppSession, AppUser, NoticeDelivery, NotificationRecipient, PortalNotice
from app.services.google_identity import GoogleIdentity
from app.services.login_throttle import MAX_FAILURES
from tests.test_api import TestSessionLocal, api_client

PASSWORD = "member-password-123"


async def _member(client, username="thanh_vien", email="member@example.com"):
    """Registers a second account and leaves the client signed in as the administrator."""
    admin_header = client.headers.pop("Authorization")
    created = await client.post("/api/auth/register", json={
        "full_name": "Thành Viên", "username": username, "email": email, "password": PASSWORD})
    assert created.status_code == 201, created.text
    client.headers["Authorization"] = admin_header
    return created.json()["user"]["id"], f"Bearer {created.json()['token']}"


async def _as(client, header, method, path, **kwargs):
    original = client.headers.get("Authorization")
    client.headers["Authorization"] = header
    try:
        return await client.request(method, path, **kwargs)
    finally:
        client.headers["Authorization"] = original


def _admin_id():
    with TestSessionLocal() as db:
        return db.scalar(select(AppUser.id).where(AppUser.username == "student_test"))


@pytest.mark.asyncio
async def test_only_administrators_reach_account_management():
    async with api_client() as client:
        for method, path in (("GET", "/api/admin/accounts"), ("POST", "/api/admin/accounts/1/lock"),
                             ("POST", "/api/admin/accounts/1/unlock"), ("POST", "/api/admin/accounts/1/sign-out"),
                             ("POST", "/api/admin/accounts/1/reset-password")):
            assert (await client.request(method, path)).status_code == 403, path
        client.headers.pop("Authorization")
        assert (await client.get("/api/admin/accounts")).status_code == 401


@pytest.mark.asyncio
async def test_list_searches_filters_and_never_exposes_secrets():
    async with api_client(admin=True) as client:
        member_id, _ = await _member(client)
        listed = (await client.get("/api/admin/accounts")).json()
        assert listed["counts"] == {"all": 2, "active": 2, "locked": 0}
        row = next(item for item in listed["items"] if item["id"] == member_id)
        assert (row["turns_used"], row["active_sessions"], row["last_turn_at"]) == (0, 1, None) and row["turn_limit"] > 0
        assert not {"password_hash", "google_subject", "form_profile"} & set(row)
        found = (await client.get("/api/admin/accounts", params={"q": "MEMBER@example"})).json()
        assert [item["id"] for item in found["items"]] == [member_id]
        # A literal % or _ is not a wildcard.
        assert (await client.get("/api/admin/accounts", params={"q": "%"})).json()["items"] == []
        await client.post(f"/api/admin/accounts/{member_id}/lock")
        locked = (await client.get("/api/admin/accounts", params={"status": "locked"})).json()
        assert [item["id"] for item in locked["items"]] == [member_id]
        assert locked["counts"] == {"all": 2, "active": 1, "locked": 1}


@pytest.mark.asyncio
async def test_locking_ends_sessions_blocks_sign_in_and_unlocking_restores_it():
    async with api_client(admin=True) as client:
        member_id, member_header = await _member(client)
        locked = await client.post(f"/api/admin/accounts/{member_id}/lock")
        assert locked.status_code == 200 and locked.json()["is_active"] is False
        assert (await _as(client, member_header, "GET", "/api/auth/me")).status_code == 401
        credentials = {"username": "thanh_vien", "password": PASSWORD}
        refused = await client.post("/api/auth/login", json=credentials)
        assert refused.status_code == 403 and "đã bị khóa" in refused.json()["detail"]
        # The wrong password learns nothing about the lock.
        assert (await client.post("/api/auth/login", json={**credentials, "password": "wrong-password-1"})).status_code == 401
        assert (await client.post(f"/api/admin/accounts/{member_id}/unlock")).json()["is_active"] is True
        assert (await client.post("/api/auth/login", json=credentials)).status_code == 200


@pytest.mark.asyncio
async def test_locked_google_account_cannot_sign_in(monkeypatch):
    from app.api import notifications as notification_api
    monkeypatch.setattr(notification_api, "get_settings", lambda: SimpleNamespace(
        google_oauth_client_id="test.apps.googleusercontent.com", app_session_hours=12,
        chat_turn_limit=50, chat_turn_limit_external=5, chat_quota_window_hours=24))
    monkeypatch.setattr(notification_api, "verify_google_identity", lambda credential, client_id: GoogleIdentity(
        subject="locked-google", email="someone@gmail.com", full_name="Google"))
    async with api_client(admin=True) as client:
        admin_header = client.headers.pop("Authorization")
        account_id = (await client.post("/api/auth/google", json={"credential": "x" * 100})).json()["user"]["id"]
        client.headers["Authorization"] = admin_header
        await client.post(f"/api/admin/accounts/{account_id}/lock")
        client.headers.pop("Authorization")
        refused = await client.post("/api/auth/google", json={"credential": "x" * 100})
        assert refused.status_code == 403 and "đã bị khóa" in refused.json()["detail"]


@pytest.mark.asyncio
async def test_reset_password_gives_a_one_time_password_and_replaces_the_old_one():
    async with api_client(admin=True) as client:
        member_id, member_header = await _member(client)
        for _ in range(MAX_FAILURES):
            await client.post("/api/auth/login", json={"username": "thanh_vien", "password": "wrong-password-1"})
        reset = await client.post(f"/api/admin/accounts/{member_id}/reset-password")
        assert reset.status_code == 200 and reset.headers["Cache-Control"] == "no-store"
        temporary = reset.json()["temporary_password"]
        assert len(temporary) >= 16
        assert (await _as(client, member_header, "GET", "/api/auth/me")).status_code == 401
        assert (await client.post("/api/auth/login", json={"username": "thanh_vien", "password": PASSWORD})).status_code == 401
        signed_in = await client.post("/api/auth/login", json={"username": "thanh_vien", "password": temporary})
        assert signed_in.status_code == 200, signed_in.text
        # The list never shows it again.
        assert temporary not in (await client.get("/api/admin/accounts")).text


@pytest.mark.asyncio
async def test_google_accounts_have_no_password_to_reset():
    async with api_client(admin=True) as client:
        member_id, _ = await _member(client)
        with TestSessionLocal() as db:
            db.get(AppUser, member_id).google_subject = "google-owner"
            db.commit()
            before = db.get(AppUser, member_id).password_hash
        refused = await client.post(f"/api/admin/accounts/{member_id}/reset-password")
        assert refused.status_code == 409
        with TestSessionLocal() as db:
            assert db.get(AppUser, member_id).password_hash == before


@pytest.mark.asyncio
async def test_sign_out_ends_every_session_but_keeps_the_account_usable():
    async with api_client(admin=True) as client:
        member_id, member_header = await _member(client)
        await client.post("/api/auth/login", json={"username": "thanh_vien", "password": PASSWORD})
        result = await client.post(f"/api/admin/accounts/{member_id}/sign-out")
        assert result.status_code == 200 and result.json()["signed_out"] == 2
        assert (await _as(client, member_header, "GET", "/api/auth/me")).status_code == 401
        assert (await client.post("/api/auth/login", json={"username": "thanh_vien", "password": PASSWORD})).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["lock", "sign-out", "reset-password"])
async def test_administrators_cannot_act_on_their_own_account(action):
    async with api_client(admin=True) as client:
        admin_id = _admin_id()
        assert (await client.post(f"/api/admin/accounts/{admin_id}/{action}")).status_code == 409
        assert (await client.get("/api/auth/me")).status_code == 200
        with TestSessionLocal() as db:
            assert db.get(AppUser, admin_id).is_active is True
            assert db.scalar(select(AppSession).where(AppSession.user_id == admin_id)) is not None


@pytest.mark.asyncio
async def test_unknown_account_is_404():
    async with api_client(admin=True) as client:
        assert (await client.post("/api/admin/accounts/999999/lock")).status_code == 404
        assert (await client.post("/api/admin/accounts/999999/unlock")).status_code == 404


def test_locked_account_receives_no_notice_mail(monkeypatch):
    import smtplib
    from datetime import datetime

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from app.core.config import Settings
    from app.core.database import Base
    from app.services.notifications import send_pending_deliveries

    sent = []

    class FakeSMTP:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def send_message(self, message): sent.append(message["To"])

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = AppUser(username="sv", password_hash="x", role="USER", is_active=False)
        db.add(user)
        db.flush()
        recipient = NotificationRecipient(owner_user_id=user.id, email="stu900000002@hnue.edu.vn", student_id="900000002")
        notice = PortalNotice(source="DTDH", external_id="1", title="Tin", published_at=datetime.utcnow(),
                              source_url="https://dtdh.hnue.edu.vn/11/1", payload_hash="h")
        db.add_all([recipient, notice])
        db.flush()
        delivery = NoticeDelivery(notice_id=notice.id, recipient_id=recipient.id, status="PENDING", attempts=0)
        db.add(delivery)
        db.commit()
        settings = Settings(smtp_host="smtp.test", smtp_from_email="advisor@test", smtp_ssl=False, smtp_starttls=False)
        assert send_pending_deliveries(db, settings) == 0
        assert delivery.status == "SKIPPED" and sent == []
