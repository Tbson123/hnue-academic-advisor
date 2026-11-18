"""Google sign-in for any verified address and the smaller quota for non-HNUE accounts (15/11/2026)."""
from types import SimpleNamespace

import pytest

from app.core.config import get_settings
from app.models.entities import AppUser, NotificationRecipient
from app.services.google_identity import GoogleIdentity
from tests.test_api import TestSessionLocal, api_client


def _google(monkeypatch, subject: str, email: str, name: str = "Người dùng Google"):
    from app.api import notifications as notification_api

    monkeypatch.setattr(notification_api, "get_settings", lambda: SimpleNamespace(
        google_oauth_client_id="test-client.apps.googleusercontent.com", app_session_hours=12,
        chat_turn_limit=50, chat_turn_limit_external=5, chat_quota_window_hours=24))
    monkeypatch.setattr(notification_api, "verify_google_identity", lambda credential, client_id: GoogleIdentity(
        subject=subject, email=email, full_name=name))


def _served_answers(monkeypatch):
    from uuid import uuid4

    from app.agents import advisor
    from app.schemas.api import AdvisorResponse

    async def answer(message, _context, _db, session_id, **_kwargs):
        return AdvisorResponse(status="OK", intent="test", summary="Trả lời", request_id=f"req_{uuid4().hex[:12]}",
                               session_id=session_id)
    monkeypatch.setattr(advisor, "answer", answer)


async def _sign_in(client):
    response = await client.post("/api/auth/google", json={"credential": "x" * 100})
    assert response.status_code == 200, response.text
    client.headers["Authorization"] = f"Bearer {response.json()['token']}"
    return response.json()["user"]


@pytest.mark.asyncio
async def test_personal_google_account_signs_in_with_external_quota(monkeypatch):
    _served_answers(monkeypatch)
    _google(monkeypatch, "google-subject-gmail", "Nguyen.Van+An@Gmail.com")
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", 2)
    async with api_client() as client:
        user = await _sign_in(client)
        assert user["account_type"] == "external" and user["student_id"] is None
        assert user["email"] == "nguyen.van+an@gmail.com" and user["username"] == "nguyen.vanan"
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["limit"], usage["tier"], usage["remaining"]) == (2, "external", 2)
        # A session of its own: the in-memory chat registry outlives a test's database.
        chat = {"message": "Xin chào", "session_id": "external_quota_session"}
        assert (await client.post("/api/advisor/sessions", json={"session_id": chat["session_id"]})).status_code == 200
        for _ in range(2):
            assert (await client.post("/api/advisor/chat", json=chat)).status_code == 200
        blocked = await client.post("/api/advisor/chat", json=chat)
        assert blocked.status_code == 429 and "hết 2 lượt hỏi" in blocked.json()["detail"]
        # The verified address decides the quota, so Settings cannot swap it for a student email.
        changed = await client.patch("/api/auth/profile", json={
            "full_name": "Người dùng Google", "username": user["username"],
            "email": "stu900005099@hnue.edu.vn", "program": "Công nghệ thông tin"})
        assert changed.status_code == 422
        # Other profile fields still save, and no notification recipient is created for a non-student.
        kept = await client.patch("/api/auth/profile", json={
            "full_name": "Tên mới", "username": user["username"],
            "email": user["email"], "program": "Công nghệ thông tin"})
        assert kept.status_code == 200, kept.text
        assert kept.json()["full_name"] == "Tên mới" and kept.json()["account_type"] == "external"
        with TestSessionLocal() as db:
            row = db.query(AppUser).filter(AppUser.google_subject == "google-subject-gmail").one()
            assert db.query(NotificationRecipient).filter(NotificationRecipient.owner_user_id == row.id).count() == 0
        # Signing in again finds the same account.
        client.headers.pop("Authorization")
        assert (await _sign_in(client))["id"] == user["id"]


@pytest.mark.asyncio
async def test_hnue_staff_google_account_keeps_the_school_quota(monkeypatch):
    _google(monkeypatch, "google-subject-staff", "giangvien@hnue.edu.vn")
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", 5)
    async with api_client() as client:
        user = await _sign_in(client)
        assert user["account_type"] == "hnue" and user["student_id"] is None
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["limit"], usage["tier"]) == (50, "hnue")


@pytest.mark.asyncio
async def test_admin_user_table_marks_external_accounts(monkeypatch):
    _google(monkeypatch, "google-subject-ext2", "someone@gmail.com")
    async with api_client(admin=True) as client:
        admin_header = client.headers["Authorization"]
        await _sign_in(client)
        client.headers["Authorization"] = admin_header
        rows = {row["username"]: row for row in (await client.get("/api/admin/usage/users")).json()}
        assert rows["someone"]["account_type"] == "external"
        assert rows["student_test"]["account_type"] == "external"  # password account, email never verified


@pytest.mark.asyncio
async def test_password_registration_takes_any_email_and_the_external_quota(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", 5)
    async with api_client() as client:
        client.headers.pop("Authorization")
        gmail = await client.post("/api/auth/register", json={
            "full_name": "Người ngoài", "username": "nguoi_ngoai", "email": "Someone@Gmail.com",
            "password": "outside-password-123"})
        assert gmail.status_code == 201, gmail.text
        assert gmail.json()["user"]["account_type"] == "external" and gmail.json()["user"]["student_id"] is None
        client.headers["Authorization"] = f"Bearer {gmail.json()['token']}"
        usage = (await client.get("/api/advisor/usage")).json()
        assert (usage["limit"], usage["tier"]) == (5, "external")
        # A stu… address typed into the form is not verified either: still external.
        student = await client.post("/api/auth/register", json={
            "full_name": "Sinh viên mật khẩu", "username": "sv_matkhau", "email": "stu900005077@hnue.edu.vn",
            "password": "student-password-123"})
        assert student.status_code == 201 and student.json()["user"]["account_type"] == "external"
        assert (await client.post("/api/auth/register", json={
            "full_name": "Sai", "username": "sai_email", "email": "khong-phai-email",
            "password": "student-password-123"})).status_code == 422


@pytest.mark.asyncio
async def test_first_google_link_takes_over_an_unverified_password_account(monkeypatch):
    _google(monkeypatch, "google-subject-real-student", "stu900000044@hnue.edu.vn", "Sinh viên thật")
    async with api_client() as client:  # fixture registers stu900000044 with a password
        old_token = client.headers.pop("Authorization")
        user = await _sign_in(client)
        assert user["username"] == "student_test" and user["account_type"] == "hnue"
        # The password chosen at registration and its sessions no longer open the account.
        client.headers["Authorization"] = old_token
        assert (await client.get("/api/auth/me")).status_code == 401
        client.headers.pop("Authorization")
        login = await client.post("/api/auth/login", json={"username": "student_test", "password": "test-password-123"})
        assert login.status_code == 401
