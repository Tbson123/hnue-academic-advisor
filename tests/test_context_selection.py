import asyncio
import json

import pytest

from app.services.context_selection import bind_selection, select_context, selection_input, selection_schema
from app.services.conversation_routing import BudgetedHistory, compact_context
from app.services.router_plan import available_sources


def history():
    return BudgetedHistory([
        {"role": "user", "sequence": 1, "content": "Tôi chưa nộp phí; không tra học bổng lúc này."},
        {"role": "assistant", "sequence": 2, "content": {"status": "OK", "summary": "Đã gửi mẫu kiểm tra chuyển khoản.",
            "source_urls": ["https://example.org/payment"], "tool_calls": [{"secret": "PRIVATE_TRACE"}]}},
    ])


def plan(message, dependency="INDEPENDENT", fields=None, sources=None):
    return {"parts": [{"current_quote": message, "dependency": dependency,
                       "field_ids": fields or [], "source_ids": sources or []}]}


def test_independent_topic_has_no_old_query_or_hard_source_candidates():
    message = "Cho tôi quy trình xin xác nhận sinh viên."
    request = selection_input(message, history())
    chosen, metrics = bind_selection(plan(message), request, budget=6000)
    assert chosen == [] and available_sources(message, chosen) == []
    assert metrics["selected_source_count"] == 0
    assert "PRIVATE_TRACE" not in json.dumps(request)


def test_follow_up_keeps_original_negation_role_and_exact_source_provenance():
    message = "Cho tôi liên kết mẫu đó, vẫn chưa nộp tiền."
    request = selection_input(message, history())
    chosen, metrics = bind_selection(plan(message, "HISTORY", ["r1.text", "r2.summary"], ["r2.s1"]),
                                    request, budget=6000)
    compact = compact_context(chosen)
    assert compact_context(compact) == compact
    payload = json.loads(compact[0]["content"]["summary"])
    assert payload["history_fields"][0]["value"] == history()[0]["content"]
    assert payload["history_fields"][0]["role"] == "user"
    assert payload["history_fields"][1]["role"] == "assistant"
    assert available_sources(message, compact) == [{"index": 1, "url": "https://example.org/payment"}]
    assert metrics["field_references"][0]["sequence"] == 1
    assert "chưa nộp" not in json.dumps(metrics, ensure_ascii=False)


def test_mixed_turn_keeps_per_part_dependency_without_copying_old_tasks_to_new_part():
    message = "Cho tôi liên kết mẫu đó và điều kiện học bổng."
    request = selection_input(message, history())
    output = {"parts": [plan("Cho tôi liên kết mẫu đó", "HISTORY", ["r2.summary"], ["r2.s1"])["parts"][0],
                        plan("điều kiện học bổng.")["parts"][0]]}
    chosen, metrics = bind_selection(output, request, budget=6000)
    assert [part["dependency"] for part in metrics["parts"]] == ["HISTORY", "INDEPENDENT"]
    payload = json.loads(chosen[0]["content"]["summary"])
    assert payload["parts"][1]["field_ids"] == [] and payload["parts"][1]["source_ids"] == []
    # This is selection, not a claim that the existing shared-scope route adapter
    # can execute every possible mixed per-task source scope.


@pytest.mark.parametrize("bad", [
    plan("invented quote"),
    plan("link?", "HISTORY", ["r8.text"]),
    plan("link?", "HISTORY", ["r1.text"], ["https://invented.invalid/"]),
    plan("link?", "INDEPENDENT", ["r1.text"]),
    plan("link?", "HISTORY", []),
])
def test_model_cannot_invent_reference_or_silently_inherit_independent_scope(bad):
    with pytest.raises(ValueError):
        bind_selection(bad, selection_input("link?", history()), budget=6000)


def test_source_reference_is_valid_even_when_text_is_from_another_message():
    request = selection_input("Xem mẫu đó.", history())
    chosen, metrics = bind_selection(plan("Xem mẫu đó.", "HISTORY", ["r1.text"], ["r2.s1"]), request, budget=6000)
    assert chosen[0]["content"]["source_urls"] == ["https://example.org/payment"]
    assert metrics["source_references"][0]["record_id"] == "r2"
    assert "Đã gửi mẫu" not in json.dumps(chosen, ensure_ascii=False)


def test_no_context_parts_keeps_current_message_for_router_without_old_history():
    request = selection_input("Chỉ xác nhận thôi nhé.", history())
    chosen, metrics = bind_selection({"parts": []}, request, budget=6000)
    assert chosen == [] and metrics["parts"] == []
    assert request["current_message"] == "Chỉ xác nhận thôi nhé."


def test_catalog_order_is_copied_whole_and_no_raw_tool_result_is_available():
    rows = BudgetedHistory([{"role": "assistant", "sequence": 2, "content": {
        "catalog": {"group": "FORMS", "page": 1, "pages": 2,
                    "items": [{"title": "Mẫu thứ nhất", "source_url": "https://example.org/one"},
                              {"title": "Mẫu thứ hai", "source_url": "https://example.org/two"}]},
        "tool_calls": [{"output": "HIDDEN_TOOL_DATA"}]}}])
    request = selection_input("Mở mẫu thứ hai.", rows)
    chosen, _ = bind_selection(plan("Mở mẫu thứ hai.", "HISTORY", ["r1.catalog"], ["r1.s2"]), request, budget=6000)
    payload = json.loads(chosen[0]["content"]["summary"])
    assert payload["history_fields"][0]["value"]["items"][1]["title"] == "Mẫu thứ hai"
    assert chosen[0]["content"]["source_urls"] == ["https://example.org/two"]
    assert "HIDDEN_TOOL_DATA" not in json.dumps(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "timeout", "invalid", "oversize"])
async def test_failure_never_restores_old_full_history(failure):
    async def invoke(request):
        if failure == "exception":
            raise RuntimeError("untrusted private error text")
        if failure == "timeout":
            await asyncio.sleep(1)
        if failure == "invalid":
            return plan("link?", "HISTORY", ["unknown"])
        return plan("link?", "HISTORY", ["r1.text"])
    selected = await select_context("link?", history(), invoke=invoke, timeout=.01,
                                    budget=1 if failure == "oversize" else 6000)
    assert selected.history == []
    assert selected.metrics["status"] == "CURRENT_ONLY_AFTER_FAILURE"
    assert "private" not in json.dumps(selected.metrics)


@pytest.mark.asyncio
async def test_no_history_needs_no_model_and_cancellation_is_not_swallowed():
    async def cancelled(_):
        raise asyncio.CancelledError
    result = await select_context("Bonjour", [], invoke=cancelled, timeout=1, budget=6000)
    assert result.metrics["status"] == "NO_HISTORY"
    with pytest.raises(asyncio.CancelledError):
        await select_context("Suite?", history(), invoke=cancelled, timeout=1, budget=6000)


def test_provider_schema_has_no_unresolved_defs():
    schema = json.dumps(selection_schema())
    assert "$ref" not in schema and "$defs" not in schema


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking", ["medium", "high"])
async def test_selector_thinking_is_separate_from_other_gemini_stages(monkeypatch, thinking):
    from types import SimpleNamespace
    import langchain_google_genai
    from app.services.context_selection import context_selector, SELECTION_PROMPT
    settings = SimpleNamespace(google_genai_use_vertexai=True, google_cloud_project="synthetic-project",
        google_cloud_location="global", gemini_routing_model="synthetic-configured-model",
        gemini_thinking_level="low", conversation_context_selection_thinking_level=thinking)
    seen = {}
    class FakeModel:
        def __init__(self, **kwargs):
            seen.update(kwargs)
        def with_structured_output(self, schema, method):
            assert schema == selection_schema() and method == "json_schema"
            return self
        async def ainvoke(self, messages):
            assert messages[0].content == SELECTION_PROMPT
            request = json.loads(messages[1].content)
            return plan(request["current_message"])
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeModel)
    request = selection_input("Câu hỏi nguyên văn", history())
    result = await context_selector(settings)(request)
    assert result == plan("Câu hỏi nguyên văn")
    assert seen["thinking_level"] == thinking and seen["vertexai"] is True
    assert seen["model"] == settings.gemini_routing_model
    assert "api_key" not in seen and seen["max_retries"] == 0
    assert settings.gemini_thinking_level == "low"


def test_selection_settings_are_opt_in_with_bounded_timeout():
    from app.core.config import Settings
    settings = Settings(_env_file=None)
    assert settings.conversation_context_selection is False
    assert settings.conversation_context_selection_thinking_level == "medium"
    assert Settings(_env_file=None, conversation_context_selection_thinking_level="high").gemini_thinking_level == "medium"
    for value in (0, 61):
        with pytest.raises(ValueError):
            Settings(_env_file=None, conversation_context_selection_timeout_seconds=value)


# Integration checks exercise advisor -> selector -> actual local-router adapter.
# Synthetic transport is unit evidence only; live HTTP/model trials are separate.
from tests.test_local_router_runtime import local_runtime, install_transport


@pytest.mark.asyncio
@pytest.mark.parametrize("selector_fails", [False, True])
async def test_advisor_keeps_current_message_verbatim_and_never_reintroduces_excluded_history(
        monkeypatch, local_runtime, selector_fails):
    from app.agents import advisor
    from app.agents.session_store import session_store
    from app.services import context_selection
    from tests.test_local_router import wire, response
    from tests.test_rag_chat import db_session
    local_runtime.conversation_context_selection = True
    local_runtime.conversation_context_guard = True
    session = "synthetic-selection-turn"
    session_store.create(session)
    session_store.add_exchange(session, "OLD_UNRELATED_QUERY", {
        "status": "OK", "summary": "OLD_UNRELATED_REPLY",
        "citations": [{"source_url": "https://example.org/old-scope"}]})
    question = "  Câu mới nguyên văn, KHÔNG thêm điều kiện.  "
    calls = []
    async def invoke(request):
        assert request["current_message"] == question
        assert "OLD_UNRELATED_QUERY" in json.dumps(request)
        if selector_fails:
            raise RuntimeError("synthetic selection failure")
        return plan(question)
    monkeypatch.setattr(context_selection, "context_selector", lambda _: invoke)
    def handle(request):
        data = json.loads(json.loads(request.content)["messages"][-1]["content"])
        calls.append(data)
        assert data["message"] == question
        assert data["history"] == data["available_sources"] == []
        return response(wire(reply="Đã hiểu câu mới."))
    install_transport(monkeypatch, handle)
    with db_session() as db:
        result = await advisor.answer(question, None, db, session)
    assert result.summary == "Đã hiểu câu mới." and len(calls) == 1
    trace = next(t for t in result.tool_calls if t["name"] == "__dialogue__")
    metric = trace["arguments"]["conversation_context"]["context_selection"]
    assert metric["status"] == ("CURRENT_ONLY_AFTER_FAILURE" if selector_fails else "SELECTED")
    assert session_store.history(session)[-2]["content"] == question


@pytest.mark.asyncio
async def test_advisor_discards_selection_after_history_changes(monkeypatch, local_runtime):
    from app.agents import advisor
    from app.agents.session_store import session_store
    from app.services import context_selection
    from tests.test_rag_chat import db_session
    local_runtime.conversation_context_selection = True
    session = "synthetic-stale-selection"
    session_store.create(session)
    session_store.add_exchange(session, "Trước đó", {"status": "OK", "summary": "Đã gửi"})
    async def invoke(request):
        session_store.add_exchange(session, "Lịch sử thay đổi", {"status": "OK", "summary": "Mới"})
        return plan(request["current_message"])
    monkeypatch.setattr(context_selection, "context_selector", lambda _: invoke)
    def forbidden(_):
        raise AssertionError("Stale selection must never reach Qwen")
    install_transport(monkeypatch, forbidden)
    with db_session() as db:
        with pytest.raises(asyncio.CancelledError):
            await advisor.answer("Câu mới", None, db, session)
