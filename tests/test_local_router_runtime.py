import asyncio
import json
import secrets
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.agents import advisor
from app.agents.session_store import AdvisorSessionStore, session_store
from tests.test_dialogue_routing_integration import forbid_heavy_work
from tests.test_local_router import response, wire
from tests.test_rag_chat import db_session, settings


@pytest.fixture
def local_runtime(monkeypatch, tmp_path):
    import langchain_google_genai

    token_file = tmp_path / "synthetic-router-token"
    token_file.write_text(secrets.token_hex(16))
    config = SimpleNamespace(**(vars(settings(tmp_path / "unused.sqlite3")) | {
        "dialogue_router_provider": "local", "local_router_url": "http://router.invalid",
        "local_router_model": "synthetic-local-model", "local_router_timeout_seconds": .05,
        "local_router_token_file": token_file, "local_router_fallback_timeout_seconds": .05,
        "google_api_key": "", "gemini_model": ""}))
    monkeypatch.setattr(advisor, "get_settings", lambda: config)
    monkeypatch.setattr(session_store, "_sessions", {})
    monkeypatch.setattr(session_store, "persistence", None)

    def forbidden(**kwargs):
        raise AssertionError("A successful local route must not construct Gemini; unconfigured fallback must fail before construction")

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", forbidden)
    return config


def install_transport(monkeypatch, handler):
    original = httpx.AsyncClient

    async def with_tokenizer(request):
        if request.url.path == '/apply-template':
            return httpx.Response(200, json={'prompt': json.dumps(json.loads(request.content)['messages'], ensure_ascii=False)})
        if request.url.path == '/tokenize':
            # A deterministic synthetic tokenizer; real tokenizer behavior has its own tests.
            content = json.loads(request.content)['content']
            return httpx.Response(200, json={'tokens': [1] * (len(content.encode('utf-8')) // 4)})
        result = handler(request)
        return await result if hasattr(result, '__await__') else result

    def factory(**kwargs):
        if str(kwargs.get("base_url", "")).startswith("http://router.invalid"):
            kwargs["transport"] = httpx.MockTransport(with_tokenizer)
        return original(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


@pytest.mark.asyncio
async def test_api_local_chats_keep_history_isolated_cancel_one_and_preserve_the_other(
        monkeypatch, local_runtime):
    from app.api import routes
    from app.services.chat_runs import ChatRunRegistry
    from app.services.conversations import ConversationRepository
    from tests.test_api import TestSessionLocal, api_client

    local_runtime.local_router_timeout_seconds = 5
    repository = ConversationRepository(TestSessionLocal)
    registry = ChatRunRegistry()
    monkeypatch.setattr(routes, "chat_runs", registry)
    monkeypatch.setattr(session_store, "persistence", repository)
    entered = {name: asyncio.Event() for name in ("alpha", "beta")}
    release_beta, cancelled_alpha = asyncio.Event(), asyncio.Event()
    seen = []

    async def handler(request):
        body = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer " + local_runtime.local_router_token_file.read_text()
        name = json.loads(body["messages"][-1]["content"])["message"]
        assert name in entered
        own, other = ("HISTORY_ALPHA", "HISTORY_BETA") if name == "alpha" else ("HISTORY_BETA", "HISTORY_ALPHA")
        serialized = json.dumps(body["messages"])
        assert own in serialized and other not in serialized
        seen.append(name)
        entered[name].set()
        if name == "alpha":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled_alpha.set()
        await release_beta.wait()
        return response(wire(reply="Đây là lời đáp riêng của beta."))

    install_transport(monkeypatch, handler)
    async with api_client() as client:
        outsider = await client.post("/api/auth/register", json={"full_name": "Synthetic outsider",
            "username": "outsider_test", "email": "stu999999999@hnue.edu.vn", "password": "synthetic-password-123"})
        assert outsider.status_code == 201
        forbid_heavy_work(monkeypatch)
        for name in entered:
            created = await client.post("/api/advisor/sessions", json={"session_id": name})
            assert created.status_code == 200
            session_store.add_exchange(name, "HISTORY_" + name.upper(), {
                "request_id": "seed-" + name, "status": "OK", "intent": "conversation",
                "summary": "Lịch sử giả lập " + name, "session_id": name})

        alpha = asyncio.create_task(client.post("/api/advisor/chat", json={
            "message": "alpha", "session_id": "alpha", "turn_id": "turn-alpha"}))
        beta = asyncio.create_task(client.post("/api/advisor/chat", json={
            "message": "beta", "session_id": "beta", "turn_id": "turn-beta"}))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 2)
            progress = await client.get('/api/advisor/sessions/alpha/progress?turn_id=turn-alpha')
            assert progress.status_code == 200 and progress.json()['status'] == 'RUNNING'
            assert progress.json()['turn_id'] == 'turn-alpha' and progress.json()['message']
            assert (await client.get('/api/advisor/sessions/alpha/progress?turn_id=older')).json()['status'] == 'IDLE'
            hidden = await client.get('/api/advisor/sessions/alpha/progress?turn_id=turn-alpha',
                headers={'Authorization': 'Bearer ' + outsider.json()['token']})
            assert hidden.status_code == 404
            duplicate = await client.post("/api/advisor/chat", json={
                "message": "overlap", "session_id": "alpha", "turn_id": "duplicate"})
            assert duplicate.status_code == 409

            forbidden = await client.post("/api/advisor/sessions/alpha/cancel", json={"turn_id": "turn-alpha"},
                headers={"Authorization": "Bearer " + outsider.json()["token"]})
            assert forbidden.status_code == 404
            assert not alpha.done() and not beta.done()

            stopped = await client.post("/api/advisor/sessions/alpha/cancel", json={"turn_id": "turn-alpha"})
            assert stopped.status_code == 200
            assert (await asyncio.wait_for(alpha, 2)).json()["status"] == "CANCELLED"
            assert cancelled_alpha.is_set() and not beta.done()
            assert (await client.get('/api/advisor/sessions/alpha/progress?turn_id=turn-alpha')).json()['status'] == 'IDLE'
            release_beta.set()
            result = (await asyncio.wait_for(beta, 2)).json()
            assert result["status"] == "OK" and result["summary"] == "Đây là lời đáp riêng của beta."
            route_trace = next(trace for trace in result["tool_calls"]
                               if trace["name"] in {"__dialogue__", "__intent_route__"})
            assert route_trace["arguments"]["provider"] == "local"
            assert result["citations"] == result["execution_plan"] == result["actions"] == []
            assert not registry.active

            restored = AdvisorSessionStore(repository)
            owner = session_store.state("alpha")["owner_user_id"]
            for name, status in [("alpha", "CANCELLED"), ("beta", "OK")]:
                assert restored.authorize(name, owner)
                history = restored.history(name)
                assert len(history) == 4 and history[-1]["content"]["status"] == status
                assert history[-2]["content"] == name
            assert sorted(seen) == ["alpha", "beta"]
        finally:
            release_beta.set()
            for task in (alpha, beta):
                if not task.done():
                    task.cancel()
            await asyncio.gather(alpha, beta, return_exceptions=True)
