import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
import httpx
import pytest
import fastapi.routing
import fastapi.dependencies.utils
import anyio.to_thread
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from app.core.database import Base, get_db
from app.main import app
from app.models.entities import AppUser, NotificationRecipient
from app.services.google_identity import GoogleIdentity


TEST_ENGINE = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestSessionLocal = sessionmaker(bind=TEST_ENGINE, autoflush=False, expire_on_commit=False)


@asynccontextmanager
async def api_client(*, admin=False):
    # Python 3.14 in this environment can deadlock AnyIO's worker-thread portal.
    # These endpoints are short local DB calls, so execute sync callables inline
    # while preserving the real ASGI routing, validation and response models.
    original_run_in_threadpool = fastapi.routing.run_in_threadpool
    original_dependency_threadpool = fastapi.dependencies.utils.run_in_threadpool
    original_anyio_threadpool = anyio.to_thread.run_sync

    async def run_inline(function, /, *args, **kwargs):
        return function(*args, **kwargs)

    async def run_thread_inline(function, /, *args, **kwargs):
        # StaticFiles also checks unmatched retired routes in a worker thread.
        # Match the same inline test strategy for that ASGI fallback.
        return function(*args)

    async def db_override():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    fastapi.routing.run_in_threadpool = run_inline
    fastapi.dependencies.utils.run_in_threadpool = run_inline
    anyio.to_thread.run_sync = run_thread_inline
    app.dependency_overrides[get_db] = db_override
    Base.metadata.drop_all(TEST_ENGINE)
    Base.metadata.create_all(TEST_ENGINE)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            registration = await client.post("/api/auth/register", json={
                "full_name": "Sinh viên kiểm thử",
                "username": "student_test",
                "email": "stu900000044@hnue.edu.vn",
                "password": "test-password-123",
            })
            assert registration.status_code == 201, registration.text
            client.headers["Authorization"] = f"Bearer {registration.json()['token']}"
            if admin:
                with TestSessionLocal() as db:
                    db.query(AppUser).filter(AppUser.username == "student_test").update({"role": "ADMIN"})
                    db.commit()
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        fastapi.routing.run_in_threadpool = original_run_in_threadpool
        fastapi.dependencies.utils.run_in_threadpool = original_dependency_threadpool
        anyio.to_thread.run_sync = original_anyio_threadpool
        Base.metadata.drop_all(TEST_ENGINE)


@pytest.mark.asyncio
async def test_core_api_flow():
    async with api_client() as client:
        assert (await client.get("/api/health")).status_code == 200
        token = client.headers.pop("Authorization")
        assert (await client.get("/api/advisor/usage")).status_code == 401
        client.headers["Authorization"] = token
        assert (await client.get("/api/advisor/usage")).status_code == 200
        for path in ("/api/advisor/tools", "/api/admin/users", "/api/advisor/sessions/any/traces"):
            assert (await client.get(path)).status_code == 404, path


@pytest.mark.asyncio
async def test_ai_gracefully_degrades_without_model(monkeypatch):
    from app.agents import advisor

    monkeypatch.setattr(advisor, "get_settings", lambda: SimpleNamespace(
        google_api_key="",
        gemini_model="",
    ))
    async with api_client() as client:
        body=(await client.post("/api/advisor/chat",json={"message":"Xin chào"})).json()
        assert body["status"] == "AI_UNAVAILABLE"


@pytest.mark.asyncio
async def test_profile_settings_and_password_change():
    async with api_client() as client:
        updated = await client.patch("/api/auth/profile", json={
            "full_name": "Sinh viên đã cập nhật",
            "username": "student_updated",
            "email": "stu900000044@hnue.edu.vn",
            "program": "Công nghệ thông tin",
        })
        assert updated.status_code == 200
        assert updated.json()["full_name"] == "Sinh viên đã cập nhật"
        assert updated.json()["username"] == "student_updated"
        changed = await client.post("/api/auth/change-password", json={
            "current_password": "test-password-123",
            "new_password": "new-test-password-456",
        })
        assert changed.status_code == 204
        logged_in = await client.post("/api/auth/login", json={
            "username": "stu900000044@hnue.edu.vn",
            "password": "new-test-password-456",
        })
        assert logged_in.status_code == 200
        assert logged_in.json()["user"]["student_id"] == "900000044"


@pytest.mark.asyncio
async def test_google_login_creates_user_and_notification_recipient(monkeypatch):
    from app.api import notifications as notification_api

    monkeypatch.setattr(notification_api, "get_settings", lambda: SimpleNamespace(
        google_oauth_client_id="test-client.apps.googleusercontent.com",
        app_session_hours=12, chat_turn_limit=50, chat_turn_limit_external=5, chat_quota_window_hours=24,
    ))
    monkeypatch.setattr(notification_api, "verify_google_identity", lambda credential, client_id: GoogleIdentity(
        subject="google-subject-900005046",
        email="stu900005046@hnue.edu.vn",
        full_name="Sinh viên Google",
    ))
    async with api_client() as client:
        config = await client.get("/api/auth/google/config")
        assert config.json()["enabled"] is True
        assert config.json()["quota"] == {"hnue": 50, "external": 5, "window_hours": 24}
        response = await client.post("/api/auth/google", json={"credential": "x" * 100})
        assert response.status_code == 200, response.text
        assert response.json()["user"]["google_connected"] is True
        assert response.json()["user"]["username"] == "stu900005046"
        with TestSessionLocal() as db:
            user = db.query(AppUser).filter(AppUser.google_subject == "google-subject-900005046").one()
            recipient = db.query(NotificationRecipient).filter(
                NotificationRecipient.owner_user_id == user.id,
            ).one()
            assert recipient.email == "stu900005046@hnue.edu.vn"


@pytest.mark.asyncio
async def test_advisor_sessions_are_private_per_account():
    async with api_client() as client:
        session_id = "private_owner_session"
        created = await client.post("/api/advisor/sessions", json={"session_id": session_id})
        assert created.status_code == 200
        second = await client.post("/api/auth/register", json={
            "full_name": "Tài khoản thứ hai",
            "username": "student_second",
            "email": "stu900005045@hnue.edu.vn",
            "password": "second-password-123",
        })
        assert second.status_code == 201
        client.headers["Authorization"] = f"Bearer {second.json()['token']}"
        assert (await client.get(f"/api/advisor/sessions/{session_id}")).status_code == 404
        listed = await client.get("/api/advisor/sessions")
        assert all(row["session_id"] != session_id for row in listed.json())


@pytest.mark.asyncio
async def test_rename_advisor_session_is_owner_only_and_validated():
    async with api_client() as client:
        session_id = "rename_me"
        assert (await client.post("/api/advisor/sessions", json={"session_id": session_id})).status_code == 200
        renamed = await client.patch(f"/api/advisor/sessions/{session_id}", json={"title": "  Học phí   2026 "})
        assert renamed.status_code == 200, renamed.text
        assert renamed.json() == {"session_id": session_id, "title": "Học phí 2026"}
        listed = await client.get("/api/advisor/sessions")
        assert next(row for row in listed.json() if row["session_id"] == session_id)["title"] == "Học phí 2026"
        assert (await client.get(f"/api/advisor/sessions/{session_id}")).json()["title"] == "Học phí 2026"
        assert (await client.patch(f"/api/advisor/sessions/{session_id}", json={"title": "   "})).status_code == 422
        assert (await client.patch(f"/api/advisor/sessions/{session_id}", json={"title": "x" * 121})).status_code == 422
        assert (await client.patch(f"/api/advisor/sessions/{session_id}", json={"name": "x"})).status_code == 422
        second = await client.post("/api/auth/register", json={
            "full_name": "Tài khoản thứ hai",
            "username": "student_rename_other",
            "email": "stu900005046@hnue.edu.vn",
            "password": "second-password-123",
        })
        assert second.status_code == 201
        client.headers["Authorization"] = f"Bearer {second.json()['token']}"
        assert (await client.patch(f"/api/advisor/sessions/{session_id}", json={"title": "Chiếm"})).status_code == 404


@pytest.mark.asyncio
async def test_history_search_endpoint_validates_and_scopes_to_owner():
    async with api_client() as client:
        assert (await client.post("/api/advisor/sessions", json={"session_id": "s_search"})).status_code == 200
        await client.patch("/api/advisor/sessions/s_search", json={"title": "Hỏi về miễn giảm học phí"})
        assert (await client.get("/api/advisor/sessions/search?q=h")).status_code == 422
        assert (await client.get("/api/advisor/sessions/search?q=" + "x" * 201)).status_code == 422
        hits = (await client.get("/api/advisor/sessions/search?q=miễn giảm")).json()
        assert [h["session_id"] for h in hits] == ["s_search"] and hits[0]["title_match"] is True
        assert (await client.get("/api/advisor/sessions/search?q=không có gì")).json() == []
        second = await client.post("/api/auth/register", json={
            "full_name": "Tài khoản thứ hai", "username": "student_search_other",
            "email": "stu900005047@hnue.edu.vn", "password": "second-password-123"})
        client.headers["Authorization"] = f"Bearer {second.json()['token']}"
        assert (await client.get("/api/advisor/sessions/search?q=miễn giảm")).json() == []
