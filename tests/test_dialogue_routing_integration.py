import asyncio
import json
from uuid import uuid4

import pytest
from sqlalchemy import event

from app.agents import academic_tools, advisor
from app.agents.session_store import AdvisorSessionStore, session_store
from app.models.entities import AppUser
from app.services import conversation_routing, form_profile, knowledge_navigation
from tests.test_rag_chat import db_session, settings


@pytest.fixture
def isolated_router(monkeypatch, tmp_path):
    monkeypatch.setattr(session_store, "_sessions", {})
    monkeypatch.setattr(session_store, "persistence", None)
    config = settings(tmp_path / "unused-corpus.sqlite3")
    config.gemini_routing_timeout_seconds = .02
    config.gemini_routing_model = "synthetic-routing-model"
    config.knowledge_reranker_model_path = "unused-reranker"
    monkeypatch.setattr(advisor, "get_settings", lambda: config)
    return config


def install_model(monkeypatch, result):
    import langchain_google_genai
    calls, constructors = [], []

    class Model:
        def __init__(self, **kwargs):
            constructors.append(kwargs)

        def with_structured_output(self, schema, method=None):
            assert schema.__name__ == "DialogueRoute" and method == "json_schema"

            class Invoker:
                async def ainvoke(self, messages):
                    calls.append(messages)
                    if isinstance(result, Exception):
                        raise result
                    if callable(result):
                        return await result(messages)
                    return result
            return Invoker()

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", Model)
    return calls, constructors


def forbid_heavy_work(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Conversation/router failure must not start business work")

    class UnvisitedCatalog:
        def __iter__(self):
            return forbidden()

    monkeypatch.setattr(advisor, "TOOLS", UnvisitedCatalog())
    monkeypatch.setattr(advisor, "PlannerExecutor", forbidden)
    monkeypatch.setattr(advisor, "execute_tool", forbidden)
    monkeypatch.setattr(advisor, "_fallback_execution_plan", forbidden)
    monkeypatch.setattr(knowledge_navigation, "is_form_query", forbidden)
    monkeypatch.setattr(academic_tools, "_local_reranker", forbidden)
    monkeypatch.setattr(form_profile, "profile_values", forbidden)


@pytest.mark.asyncio
async def test_dialogue_returns_before_catalog_navigation_reranker_and_planner(monkeypatch, isolated_router):
    calls, constructors = install_model(monkeypatch, {"intent": "CONVERSATION", "reply": "  Mình đây.  "})
    forbid_heavy_work(monkeypatch)
    session_id = uuid4().hex
    with db_session() as db:
        response = await advisor.answer(".heloo", None, db, session_id)

    assert response.status == "OK" and response.intent == "conversation"
    assert response.summary == "Mình đây."
    assert len(calls) == len(constructors) == 1
    assert constructors[0]["model"] == isolated_router.gemini_routing_model
    assert constructors[0]["max_retries"] == 0
    assert response.execution_plan == response.result_blocks == response.citations == response.actions == []
    assert [trace["name"] for trace in response.tool_calls] == ["__dialogue__"]
    trace = response.tool_calls[0]
    assert trace["duration_ms"] >= 0 and trace["arguments"]["input_characters"] > 0
    assert len(session_store.history(session_id)) == 2
    assert session_store.history(session_id)[-1]["content"]["summary"] == response.summary


@pytest.mark.asyncio
async def test_source_history_is_compact_and_saved_profile_is_not_read(monkeypatch, isolated_router):
    calls, _ = install_model(monkeypatch, {"intent": "CONVERSATION", "reply": "Mình đây nhé."})
    forbid_heavy_work(monkeypatch)
    session_id = uuid4().hex
    session_store.add_exchange(session_id, "Em cần mẫu đơn chuyển điểm.", {
        "status": "PARTIAL", "summary": "Đã mở mẫu chuyển điểm.",
        "sections": [{"title": "Mẫu chuyển điểm", "content": "SOURCE_BODY_SENTINEL",
                      "items": ["SOURCE_ITEM_SENTINEL"]}],
        "presentation_blocks": [{"type": "source_table", "title": "Mẫu chuyển điểm",
                                  "form_template_id": "FORM_DIGEST_SENTINEL",
                                  "images": ["RAW_IMAGE_SENTINEL"]}],
        "tool_calls": [{"output": "TOOL_SENTINEL"}],
        "result_blocks": [{"data": "TRANSCRIPT_SENTINEL"}],
        "profile": {"national_id_number": "PROFILE_META_SENTINEL"},
    })

    def no_sql(*args):
        raise AssertionError("Ordinary dialogue must not query profile/academic data")

    with db_session() as db:
        db.add(AppUser(username="synthetic-profile", password_hash="test-only",
                       full_name="PRIVATE_NAME_SENTINEL", form_profile={"phone": "PRIVATE_PHONE_SENTINEL"}))
        db.commit()
        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", no_sql)
        try:
            response = await advisor.answer(".heloo", None, db, session_id)
        finally:
            event.remove(engine, "before_cursor_execute", no_sql)

    assert response.status == "OK"
    payload = json.loads(calls[0][1].content)
    assert payload["message"] == ".heloo"
    assert payload["history"][-1]["content"] == {
        "summary": "Đã mở mẫu chuyển điểm.", "section_titles": ["Mẫu chuyển điểm"],
        "form_previews": [{"title": "Mẫu chuyển điểm"}],
    }
    assert "SENTINEL" not in json.dumps(payload)
    assert "TOOL CATALOG" not in calls[0][1].content


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, expected", [
    ("quota", "hạn mức"), ("billing", "số dư"), ("auth", "quyền truy cập"),
    ("schema", "chưa hiểu"), ("timeout", "thời gian"),
])
async def test_route_failure_is_typed_and_never_guesses_or_runs_tools(monkeypatch, isolated_router, failure, expected):
    async def never_finishes(messages):
        await asyncio.Event().wait()

    output = {
        "quota": RuntimeError("429 RESOURCE_EXHAUSTED quota"),
        "billing": RuntimeError("402 RESOURCE_EXHAUSTED prepayment credits depleted"),
        "auth": RuntimeError("403 PERMISSION_DENIED"),
        "schema": {"intent": "BUSINESS", "reply": "unsupported free reply"},
        "timeout": never_finishes,
    }[failure]
    calls, _ = install_model(monkeypatch, output)
    forbid_heavy_work(monkeypatch)
    session_id = uuid4().hex
    with db_session() as db:
        response = await advisor.answer("Em cần mẫu đơn học bổng.", None, db, session_id)

    assert response.status == "AI_UNAVAILABLE" and expected in response.summary
    assert response.intent == "system_error"
    assert len(calls) == 1
    assert response.execution_plan == response.result_blocks == response.actions == response.citations == []
    assert [trace["name"] for trace in response.tool_calls] == ["__intent_route__"]
    trace = response.tool_calls[0]
    assert trace["output"]["status"] == "FAILED" and trace["error"]
    assert trace["duration_ms"] >= 0
    saved = session_store.history(session_id)
    assert len(saved) == 2 and saved[-1]["content"]["status"] == "AI_UNAVAILABLE"


@pytest.mark.asyncio
async def test_stop_during_routing_persists_cancelled_without_business_work(monkeypatch, isolated_router):
    from app.api import routes
    from app.services.chat_runs import ChatRunRegistry
    from app.services.conversations import ConversationRepository
    from tests.test_api import TestSessionLocal, api_client

    entered, stopped = asyncio.Event(), asyncio.Event()

    async def blocked(messages):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    isolated_router.gemini_routing_timeout_seconds = 5
    calls, _ = install_model(monkeypatch, blocked)
    forbid_heavy_work(monkeypatch)
    registry = ChatRunRegistry()
    repository = ConversationRepository(TestSessionLocal)
    monkeypatch.setattr(routes, "chat_runs", registry)
    monkeypatch.setattr(session_store, "persistence", repository)
    session_id, turn_id = uuid4().hex, uuid4().hex

    async with api_client() as client:
        assert (await client.post("/api/advisor/sessions", json={"session_id": session_id})).status_code == 200
        pending = asyncio.create_task(client.post("/api/advisor/chat", json={
            "message": ".heloo", "session_id": session_id, "turn_id": turn_id,
        }))
        await asyncio.wait_for(entered.wait(), 1)
        cancellation = await client.post(f"/api/advisor/sessions/{session_id}/cancel", json={"turn_id": turn_id})
        assert cancellation.status_code == 200 and cancellation.json()["status"] == "CANCELLED"
        response = await pending
        assert response.status_code == 200 and response.json()["status"] == "CANCELLED"
        assert stopped.is_set() and len(calls) == 1
        owner = session_store.state(session_id)["owner_user_id"]
        restored = AdvisorSessionStore(repository)
        assert restored.authorize(session_id, owner)
        history = restored.history(session_id)
        assert len(history) == 2 and history[-1]["content"]["status"] == "CANCELLED"
        assert history[-1]["content"]["tool_calls"] == []
    assert not registry.active
