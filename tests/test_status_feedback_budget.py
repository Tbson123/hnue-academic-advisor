"""Service notice, ratings people send about answers, and the daily AI spending cap."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.models.entities import AnswerFeedback, AppSession, AppUser, ChatUsageEvent
from app.services import service_status as status_service
from app.services.conversations import ConversationRepository
from tests.test_api import TestSessionLocal, api_client


def _no_model(monkeypatch):
    from app.agents import advisor
    monkeypatch.setattr(advisor, "get_settings", lambda: SimpleNamespace(google_api_key="", gemini_model=""))


async def _answered_turn(client):
    """A turn stored the way the running app stores it (the API tests run without the persistence layer)."""
    session_id, request_id = f"rating_{uuid4().hex[:12]}", f"req_{uuid4().hex[:12]}"
    assert (await client.post("/api/advisor/sessions", json={"session_id": session_id})).status_code == 200
    with TestSessionLocal() as db:
        owner_id = db.scalar(select(AppUser.id).where(AppUser.username == "student_test"))
    repository = ConversationRepository(TestSessionLocal)
    repository.ensure(session_id, owner_id)
    repository.append_exchange(session_id, owner_id, "Câu hỏi riêng tư", {"request_id": request_id, "summary": "Trả lời"})
    return session_id, request_id


def _prices(monkeypatch, budget):
    settings = get_settings()
    monkeypatch.setattr(settings, "gemini_price_input_per_million", 1.0)
    monkeypatch.setattr(settings, "gemini_price_output_per_million", 1.0)
    monkeypatch.setattr(settings, "gemini_daily_budget_usd", budget)
    monkeypatch.setattr(settings, "chat_turn_limit", 50)
    monkeypatch.setattr(settings, "chat_turn_limit_external", 50)


def _spend(tokens, *, when=None):
    with TestSessionLocal() as db:
        user_id = db.scalar(select(AppUser.id).where(AppUser.username == "student_test"))
        db.add(ChatUsageEvent(user_id=user_id, session_id="spent", turn_id=uuid4().hex, status="OK",
                              input_tokens=tokens, created_at=when or datetime.now(UTC)))
        db.commit()


@pytest.mark.asyncio
async def test_status_is_public_and_reports_a_stopped_search_service(monkeypatch):
    monkeypatch.setattr(status_service, "_document_search_available", lambda settings: False)
    async with api_client() as client:
        client.headers.pop("Authorization")
        result = await client.get("/api/status")
        assert result.status_code == 200 and result.headers["Cache-Control"] == "no-store"
        assert result.json() == {"document_search_available": False, "ai_budget_exhausted": False,
                                 "ai_budget_resets_at": None}


def test_search_probe_treats_an_unreachable_service_as_unavailable(tmp_path):
    token = tmp_path / "token"
    token.write_text("secret")
    closed_port = SimpleNamespace(knowledge_inference_url="http://127.0.0.1:9", knowledge_inference_token_file=token)
    assert status_service._document_search_available(closed_port) is False
    assert status_service._document_search_available(SimpleNamespace(knowledge_inference_url=None)) is True


@pytest.mark.asyncio
async def test_rating_is_saved_changed_and_removed_by_its_owner(monkeypatch):
    _no_model(monkeypatch)
    async with api_client() as client:
        session_id, request_id = await _answered_turn(client)
        path = f"/api/advisor/sessions/{session_id}/feedback"
        saved = await client.put(f"{path}/{request_id}", json={"rating": "DOWN", "comment": "  Sai học phí  "})
        assert saved.status_code == 200, saved.text
        assert (await client.put(f"{path}/{request_id}", json={"rating": "UP"})).status_code == 200
        assert (await client.get(path)).json()["items"] == {request_id: "UP"}
        with TestSessionLocal() as db:
            assert db.scalar(select(AnswerFeedback.comment)) is None
        assert (await client.delete(f"{path}/{request_id}")).status_code == 204
        assert (await client.get(path)).json()["items"] == {}


@pytest.mark.asyncio
async def test_rating_rejects_unknown_answers_bad_input_and_other_peoples_chats(monkeypatch):
    _no_model(monkeypatch)
    async with api_client() as client:
        session_id, request_id = await _answered_turn(client)
        path = f"/api/advisor/sessions/{session_id}/feedback"
        assert (await client.put(f"{path}/req_missing", json={"rating": "UP"})).status_code == 404
        assert (await client.put(f"{path}/{request_id}", json={"rating": "MAYBE"})).status_code == 422
        assert (await client.put(f"{path}/{request_id}", json={"rating": "UP", "comment": "x" * 501})).status_code == 422
        owner = client.headers.pop("Authorization")
        other = await client.post("/api/auth/register", json={"full_name": "Người khác", "username": "nguoi_khac",
                                                              "email": "other@example.com", "password": "other-password-123"})
        client.headers["Authorization"] = f"Bearer {other.json()['token']}"
        assert (await client.put(f"{path}/{request_id}", json={"rating": "DOWN"})).status_code == 404
        assert (await client.get(path)).status_code == 404
        client.headers["Authorization"] = owner
        assert (await client.get(path)).json()["items"] == {}


@pytest.mark.asyncio
async def test_admin_sees_sent_ratings_only_while_the_chat_exists(monkeypatch):
    _no_model(monkeypatch)
    async with api_client(admin=True) as client:
        session_id, request_id = await _answered_turn(client)
        await client.put(f"/api/advisor/sessions/{session_id}/feedback/{request_id}",
                         json={"rating": "DOWN", "comment": "Thiếu nguồn"})
        listed = (await client.get("/api/admin/feedback")).json()
        assert listed["counts"] == {"UP": 0, "DOWN": 1}
        row = listed["items"][0]
        assert (row["question"], row["comment"], row["rating"]) == ("Câu hỏi riêng tư", "Thiếu nguồn", "DOWN")
        assert row["answer"]
        assert (await client.get("/api/admin/feedback", params={"rating": "UP"})).json()["items"] == []
        with TestSessionLocal() as db:
            owner_id = db.scalar(select(AppUser.id).where(AppUser.username == "student_test"))
        ConversationRepository(TestSessionLocal).delete(session_id, owner_id)
        assert (await client.get("/api/admin/feedback")).json() == {"counts": {"UP": 0, "DOWN": 0}, "items": []}


@pytest.mark.asyncio
async def test_students_cannot_read_the_ratings_of_others():
    async with api_client() as client:
        assert (await client.get("/api/admin/feedback")).status_code == 403


@pytest.mark.asyncio
async def test_daily_budget_stops_students_and_tells_the_interface(monkeypatch):
    monkeypatch.setattr(status_service, "_document_search_available", lambda settings: True)
    _prices(monkeypatch, 1.0)
    _no_model(monkeypatch)
    async with api_client() as client:
        _spend(1_000_000)
        blocked = await client.post("/api/advisor/chat", json={"message": "Xin chào"})
        assert blocked.status_code == 429 and "ngân sách AI" in blocked.json()["detail"]
        assert int(blocked.headers["Retry-After"]) > 0
        with TestSessionLocal() as db:
            assert db.query(ChatUsageEvent).count() == 1  # the blocked request wrote nothing
        state = (await client.get("/api/status")).json()
        assert state["ai_budget_exhausted"] is True and state["ai_budget_resets_at"]


@pytest.mark.asyncio
async def test_daily_budget_counts_only_today_and_never_blocks_admins(monkeypatch):
    _prices(monkeypatch, 1.0)
    _no_model(monkeypatch)
    async with api_client() as client:
        _spend(5_000_000, when=datetime.now(UTC) - timedelta(days=2))
        assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200
    async with api_client(admin=True) as client:
        _spend(1_000_000)
        assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200
        budget = (await client.get("/api/admin/usage/overview?days=7")).json()["budget"]
        assert (budget["limit_usd"], budget["spent_today_usd"], budget["exhausted"]) == (1.0, 1.0, True)


@pytest.mark.asyncio
async def test_no_budget_or_no_price_means_no_cap(monkeypatch):
    _prices(monkeypatch, None)
    _no_model(monkeypatch)
    async with api_client() as client:
        _spend(50_000_000)
        assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200
        settings = get_settings()
        monkeypatch.setattr(settings, "gemini_daily_budget_usd", 1.0)
        monkeypatch.setattr(settings, "gemini_price_input_per_million", None)
        assert (await client.post("/api/advisor/chat", json={"message": "Xin chào"})).status_code == 200


@pytest.mark.asyncio
async def test_signing_in_clears_expired_sessions_only():
    async with api_client() as client:
        with TestSessionLocal() as db:
            user_id = db.scalar(select(AppUser.id).where(AppUser.username == "student_test"))
            db.add(AppSession(user_id=user_id, token_hash="e" * 64, expires_at=datetime.utcnow() - timedelta(hours=1)))
            db.commit()
        assert (await client.post("/api/auth/login", json={"username": "student_test", "password": "test-password-123"})).status_code == 200
        assert (await client.get("/api/auth/me")).status_code == 200
        with TestSessionLocal() as db:
            assert db.scalar(select(AppSession).where(AppSession.token_hash == "e" * 64)) is None
