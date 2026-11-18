"""Synthetic contract checks for local context selection, not semantic model QA."""
import asyncio
from copy import deepcopy
import json

import httpx
import pytest

from app.services import context_selection, qwen_context
from app.services.conversation_memory import estimate_token_upper_bound, message_record
from app.services.conversation_routing import BudgetedHistory
from app.services.local_router import LocalRouterFailure


REAL_CLIENT = httpx.AsyncClient
UNSET = object()
CURRENT = "Còn điều kiện đó áp dụng với khóa K74 không?"
URL = "https://example.org/conditions"


def pair(sequence=1, *, original="Câu hỏi gốc của sinh viên", feedback=UNSET,
         queries=UNSET, title="Điều kiện học tập", url=URL):
    answer = {
        "status": "OK", "summary": "NARRATIVE_MUST_NOT_REACH_SELECTOR",
        "sections": [{"title": "NARRATIVE_SECTION", "content": "ANSWER_BODY_SECRET",
                      "items": ["ANSWER_ITEM_SECRET"]}],
        "citations": [{"document_title": title, "source_url": url,
                       "excerpt": "CITATION_EXCERPT_SECRET"}] if title else [],
        "tool_calls": [{"name": "search_official_documents", "output": "TOOL_SECRET"}],
        "confirmation_token": "CREDENTIAL_SECRET",
    }
    if queries is UNSET:
        queries = [{"query": "Điều kiện học tập đối với khóa K73", "search_intent": "CONTENT"}]
    if queries is not None:
        answer["routing_queries"] = deepcopy(queries)
    if feedback is not UNSET:
        answer["feedback"] = feedback
    return [message_record(sequence, "user", original),
            message_record(sequence + 1, "assistant", answer)]


def many_pairs(count):
    return [record for i in range(count) for record in pair(2 * i + 1,
        original=f"Câu hỏi gốc {i + 1}", queries=[{
            "query": f"Điều kiện học tập số {i + 1}", "search_intent": "CONTENT"}],
        title=f"Văn bản {i + 1}", url=f"https://example.org/doc-{i + 1}")]


def selection(*, fields=("m1.text",), sources=(), need_older_history=False):
    return {"field_ids": list(fields), "source_ids": list(sources),
            "need_older_history": need_older_history}


def envelope(result=None, **changes):
    return {"content": json.dumps(selection(fields=[]) if result is None else result, ensure_ascii=False),
            "stop": True, "truncated": False,
            "generation_settings": {"lora": [{"id": 0, "scale": 0.0}]}, **changes}


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "synthetic-token"
    path.write_text("synthetic-test-token-only", encoding="utf-8")
    return path


def install_transport(monkeypatch, *, responses=None, token_count=10, completion_hook=None):
    """All HTTP is intercepted; unknown hosts/endpoints fail the test immediately."""
    calls, requests = [], []
    responses = list(responses or [envelope()])

    async def handler(request):
        assert request.url.host == "router.invalid"
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer synthetic-test-token-only"
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/apply-template":
            requests.append(json.loads(body["messages"][1]["content"]))
            return httpx.Response(200, json={"prompt": "synthetic-server-rendered-chat-template"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(token_count))})
        if request.url.path == "/completion":
            if completion_hook is not None:
                return await completion_hook(request)
            assert responses, "Unexpected extra inference/retry"
            return httpx.Response(200, json=responses.pop(0))
        pytest.fail(f"Unexpected endpoint: {request.url.path}")

    monkeypatch.setattr(qwen_context.httpx, "AsyncClient", lambda **kwargs:
                        REAL_CLIENT(**kwargs, transport=httpx.MockTransport(handler)))
    return calls, requests


async def select(token_file, messages=None, message=CURRENT, **kwargs):
    kwargs.setdefault('bundled_history', False)  # Pin flat controls separately from bundled production input.
    return await qwen_context.select_local_context(message, pair() if messages is None else messages,
        base_url="http://router.invalid", model="synthetic-qwen-base", token_file=token_file, **kwargs)


@pytest.mark.parametrize("feedback", [UNSET, "like", None])
def test_query_projection_uses_actual_router_query_for_like_and_unrated(feedback):
    records = pair(feedback=feedback)
    history, metrics = qwen_context.query_title_history(records)
    assert history[0]["content"] == "CONTENT: Điều kiện học tập đối với khóa K73"
    assert history[1]["content"]["section_titles"] == ["Điều kiện học tập"]
    assert metrics["query_turns"] == 1 and metrics["original_turns"] == 0
    assert metrics["unrated_is_verified"] is False


@pytest.mark.parametrize("feedback,queries", [
    ("dislike", UNSET), (UNSET, None), ("like", []),
    ("like", [{"query": "x", "search_intent": "CONTENT"}]),
    ("like", [{"query": "Nội dung hợp lệ", "search_intent": "UNKNOWN"}]),
])
def test_dislike_or_missing_usable_query_preserves_original_question(feedback, queries):
    original = "  Câu hỏi gốc, giữ nguyên phủ định: KHÔNG hỏi khóa K73.\n"
    history, metrics = qwen_context.query_title_history(pair(
        original=original, feedback=feedback, queries=queries))
    assert history[0]["content"] == original
    assert metrics["original_turns"] == 1 and metrics["query_turns"] == 0


def test_query_projection_keeps_multiple_actions_separate_and_excludes_answer_secrets():
    records = pair(queries=[{"query": "Lấy mẫu đơn miễn học phí", "search_intent": "FORM"},
                            {"query": "Thủ tục miễn học phí", "search_intent": "CONTENT"}])
    before = deepcopy(records)
    history, _ = qwen_context.query_title_history(records)
    assert history[0]["content"] == "FORM: Lấy mẫu đơn miễn học phí\nCONTENT: Thủ tục miễn học phí"
    text = json.dumps(history, ensure_ascii=False)
    for hidden in ("NARRATIVE_MUST_NOT_REACH_SELECTOR", "NARRATIVE_SECTION", "ANSWER_BODY_SECRET",
                   "ANSWER_ITEM_SECRET", "CITATION_EXCERPT_SECRET", "TOOL_SECRET", "CREDENTIAL_SECRET"):
        assert hidden not in text
    assert records == before


def test_urls_from_answer_narrative_are_not_promoted_to_visible_title_sources():
    explicit = "https://example.org/user-selected"
    answer_only = "https://example.org/narrative-private-target"
    records = [message_record(1, "user", f"Mình chọn nguồn {explicit}"),
        message_record(2, "assistant", {
            "status": "OK", "summary": f"NARRATIVE_SECRET {answer_only}",
            "sections": [{"content": "https://example.org/section-private-target"}],
            "routing_queries": [{"query": "Điều kiện học tập", "search_intent": "CONTENT"}],
            "citations": [{"document_title": "Nguồn hiển thị", "source_url": URL}],
        })]
    history, _ = qwen_context.query_title_history(records)
    request = qwen_context.local_selection_input(CURRENT, history)
    assert {source["url"] for source in request["sources"]} == {explicit, URL}
    assert "narrative-private-target" not in json.dumps(request)
    assert "section-private-target" not in json.dumps(request)


def test_catalog_selection_preserves_visible_order_and_page_without_private_fields():
    catalog = {"group": "FORMS", "query": "thi", "page": 2, "pages": 3,
        "private_debug": "CATALOG_SECRET", "items": [
            {"title": "Mẫu hoãn thi", "source_url": "https://example.org/postpone", "excerpt": "ITEM_SECRET"},
            {"title": "Mẫu thi lại", "source_url": "https://example.org/retest"}]}
    records = [message_record(1, "user", "Liệt kê trang hai các mẫu liên quan thi"),
        message_record(2, "assistant", {"status": "OK", "routing_queries": [],
            "presentation_blocks": [{"type": "catalog", "catalog": catalog}]})]
    history, _ = qwen_context.query_title_history(records)
    request = qwen_context.local_selection_input(CURRENT, history)
    chosen, _ = qwen_context.bind_local_selection(selection(fields=["m2.catalog"]), request, budget=6000)
    selected = chosen[0]["content"]["catalog"]
    assert chosen[0]['sequence'] == 2
    assert selected == {"group": "FORMS", "query": "thi", "page": 2, "pages": 3,
        "items": [{"title": "Mẫu hoãn thi", "source_url": "https://example.org/postpone"},
                  {"title": "Mẫu thi lại", "source_url": "https://example.org/retest"}]}
    assert "CATALOG_SECRET" not in json.dumps(request)
    assert "ITEM_SECRET" not in json.dumps(request)


def test_only_complete_adjacent_user_assistant_pairs_are_candidates():
    records = [message_record(1, "user", "Mồ côi"),
               message_record(3, "assistant", {"summary": "Sai sequence"}),
               *pair(5), message_record(7, "user", "Câu đang chạy chưa có đáp án")]
    history, metrics = qwen_context.query_title_history(records)
    assert [row["sequence"] for row in history] == [5, 6]
    assert metrics["candidate_turns"] == 1


def test_default_window_keeps_eight_whole_pairs():
    history, metrics = qwen_context.query_title_history(many_pairs(12))
    assert isinstance(history, BudgetedHistory)
    assert [row["sequence"] for row in history] == list(range(9, 25))
    assert metrics["candidate_turns"] == 8 and metrics["omitted_turns"] == 4


def test_budget_drops_old_pairs_without_cutting_user_text():
    records = many_pairs(4)
    last_two, _ = qwen_context.query_title_history(records[-4:])
    budget = estimate_token_upper_bound(last_two)
    history, metrics = qwen_context.query_title_history(records, budget=budget)
    assert history == last_two and [row["sequence"] for row in history] == [5, 6, 7, 8]
    assert estimate_token_upper_bound(history) <= budget
    assert metrics["omitted_turns"] == 2
    empty, metrics = qwen_context.query_title_history(records, budget=1)
    assert empty == [] and metrics["omitted_turns"] == 4


def test_current_literal_and_stable_sequence_ids_survive_window_expansion():
    records = many_pairs(20)
    literal = "  Không đổi K74 thành K73!\nCòn ‘mẫu thứ hai’ thì sao?  "
    small, _ = qwen_context.query_title_history(records, turns=8)
    large, _ = qwen_context.query_title_history(records, turns=16)
    first = qwen_context.local_selection_input(literal, small)
    second = qwen_context.local_selection_input(literal, large)
    assert first["current_message"] == literal == second["current_message"]
    assert first["history_fields"][0]["field_id"] == "m25.text"
    assert first["sources"][0] == {"source_id": "m26.s1", "record_id": "m26", "url": "https://example.org/doc-13",
        "title": "Văn bản 13", "display_index": 1, "role": "assistant", "sequence": 26}
    larger_fields = {row["field_id"]: row for row in second["history_fields"]}
    larger_sources = {row["source_id"]: row for row in second["sources"]}
    assert all(larger_fields[row["field_id"]] == row for row in first["history_fields"])
    assert all(larger_sources[row["source_id"]] == row for row in first["sources"])


def test_source_record_without_text_fields_retains_original_sequence_identity():
    request = qwen_context.local_selection_input(CURRENT, BudgetedHistory([
        {"role": "assistant", "sequence": 10, "content": {"source_urls": [URL]}}]))
    assert request["history_fields"] == []
    assert request["sources"] == [{"source_id": "m10.s1", "record_id": "m10", "url": URL,
                                   "role": "assistant", "sequence": 10}]


def test_binding_copies_only_selected_original_fields_and_sources():
    records = [*pair(1, url=URL), *pair(3, title="Nguồn không chọn", url="https://example.org/other")]
    history, _ = qwen_context.query_title_history(records)
    request = qwen_context.local_selection_input(CURRENT, history)
    chosen, metrics = qwen_context.bind_local_selection(
        selection(sources=["m2.s1"]), request, budget=6000)
    assert chosen[0] == {'role': 'user', 'sequence': 1, 'content': history[0]['content'],
                         'original_text': records[0]['content']}
    assert chosen[1]["content"]["source_urls"] == [URL]
    assert chosen[1]['sequence'] == 2
    assert chosen.selected_sources[0]['source_id'] == 'm2.s1'
    assert "https://example.org/other" not in json.dumps(chosen)
    assert metrics["field_references"][0]["sequence"] == 1
    assert metrics["source_references"][0]["record_id"] == "m2"


@pytest.mark.parametrize("result", [
    selection(fields=["m999.text"]), selection(sources=["m2.s999"]),
    selection(fields=["m1.text", "m1.text"]), selection(sources=["m2.s1", "m2.s1"]),
    {**selection(), "url": "https://invented.example/private"},
    {**selection(), "query": "Câu hỏi model tự viết lại"},
    {**selection(), "current_quote": "Câu model tự chép hoặc sửa"},
    {**selection(), "dependency": "INDEPENDENT"},
    {"field_ids": ["m1.text"], "source_ids": []},
    {"parts": []},
])
def test_binding_rejects_unknown_duplicate_extra_or_missing_reference_fields(result):
    history, _ = qwen_context.query_title_history(pair())
    request = qwen_context.local_selection_input(CURRENT, history)
    with pytest.raises(ValueError):
        qwen_context.bind_local_selection(result, request, budget=6000)


@pytest.mark.parametrize("flag", [0, 1, "true", "false", None, [], {}])
def test_binding_requires_strict_boolean_for_older_history(flag):
    history, _ = qwen_context.query_title_history(pair())
    request = qwen_context.local_selection_input(CURRENT, history)
    with pytest.raises(ValueError):
        qwen_context.bind_local_selection(selection(need_older_history=flag), request, budget=6000)


@pytest.mark.parametrize("updates", [
    {"field_ids": "m1.text"}, {"source_ids": "m2.s1"},
    {"field_ids": [1]}, {"source_ids": [False]},
])
def test_binding_requires_lists_of_string_ids(updates):
    history, _ = qwen_context.query_title_history(pair())
    request = qwen_context.local_selection_input(CURRENT, history)
    with pytest.raises(ValueError):
        qwen_context.bind_local_selection({**selection(), **updates}, request, budget=6000)


def test_no_references_keeps_current_message_without_inventing_context():
    history, _ = qwen_context.query_title_history(pair())
    request = qwen_context.local_selection_input(CURRENT, history)
    before = deepcopy(request)
    chosen, metrics = qwen_context.bind_local_selection(selection(fields=[]), request, budget=6000)
    assert chosen == [] and metrics["selected_source_count"] == 0
    assert request == before and request["current_message"] == CURRENT


def test_source_only_binding_uses_supplied_url_without_extra_prose():
    history, _ = qwen_context.query_title_history(pair())
    request = qwen_context.local_selection_input(CURRENT, history)
    chosen, metrics = qwen_context.bind_local_selection(selection(
        fields=[], sources=["m2.s1"]), request, budget=6000)
    assert chosen == [{"role": "assistant", "sequence": 2, "content": {"source_urls": [URL],
        "source_titles": [{"title": "Điều kiện học tập", "url": URL, "display_index": 1}]}}]
    assert metrics["selected_source_count"] == 1


@pytest.mark.parametrize("adapters,expected", [
    ([{"id": 0, "scale": 0.0}], True), ([{"id": 0, "scale": 0}], True),
    ([{"id": 0, "scale": 1.0}], False), ([{"id": 1, "scale": 0.0}], False),
    ([{"id": False, "scale": 0.0}], False), ([{"id": 0, "scale": False}], False),
    ([{"id": 0, "scale": "0.0"}], False), ([], False), (None, False),
    ([{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}], False),
])
def test_effective_base_adapter_requires_exact_numeric_identity(adapters, expected):
    assert qwen_context.effective_lora({"generation_settings": {"lora": adapters}}, 0, 0.0) is expected


@pytest.mark.asyncio
async def test_native_base_request_uses_lora_zero_and_no_cache_or_foreign_model(monkeypatch, token_file):
    def forbidden(*args, **kwargs):
        pytest.fail("The local selector must never construct a foreign-model fallback")
    monkeypatch.setattr(context_selection, "context_selector", forbidden)
    calls, requests = install_transport(monkeypatch)
    literal = "  Còn điều kiện đó?\nKhông cần viết lại câu này.  "
    result = await select(token_file, message=literal)
    assert [path for path, _ in calls] == ["/apply-template", "/tokenize", "/completion"]
    assert calls[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests[0]["current_message"] == literal
    completion = calls[-1][1]
    assert completion["lora"] == [{"id": 0, "scale": 0.0}]
    assert completion["cache_prompt"] is False
    assert completion["prompt"] == "synthetic-server-rendered-chat-template"
    schema = completion["json_schema"]
    assert set(schema["properties"]) == {"field_ids", "source_ids", "need_older_history"}
    assert set(schema["required"]) == {"field_ids", "source_ids", "need_older_history"}
    assert schema["properties"]["need_older_history"]["type"] == "boolean"
    assert result.metrics["attempts"][0]["adapter_confirmed"] is True


@pytest.mark.asyncio
async def test_input_token_limit_rejects_before_inference(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, token_count=8192 - 384 - 128 + 1)
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file, input_limit=8192)
    assert caught.value.reason == "INPUT_TOO_LARGE"
    assert [path for path, _ in calls] == ["/apply-template", "/tokenize"]


@pytest.mark.asyncio
async def test_exact_input_budget_boundary_is_accepted(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, token_count=8192 - 384 - 128)
    result = await select(token_file, input_limit=8192)
    assert result.metrics["status"] == "SELECTED"
    assert calls[-1][0] == "/completion"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad,reason", [
    (envelope(content="not JSON"), "INVALID_SELECTION"),
    (envelope({"field_ids": "not a list", "source_ids": [], "need_older_history": False}), "INVALID_SELECTION"),
    (envelope(selection(fields=["m404.text"])), "INVALID_SELECTION"),
    (envelope(truncated=True), "TRUNCATED"), (envelope(stop=False), "TRUNCATED"),
    (envelope(generation_settings={}), "BASE_ADAPTER_NOT_CONFIRMED"),
    (envelope(generation_settings={"lora": [{"id": 0, "scale": 1.0}]}), "BASE_ADAPTER_NOT_CONFIRMED"),
    # A malformed envelope can be rejected at shape or adapter-confirmation validation.
    ([], ("INVALID_SELECTION", "BASE_ADAPTER_NOT_CONFIRMED")),
])
async def test_invalid_or_truncated_or_unconfirmed_output_is_rejected_without_fallback(
        monkeypatch, token_file, bad, reason):
    calls, _ = install_transport(monkeypatch, responses=[bad])
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file)
    accepted_reasons = reason if isinstance(reason, tuple) else (reason,)
    assert caught.value.kind == "CONTEXT_SELECTION" and caught.value.reason in accepted_reasons
    assert caught.value.failed_plans == []
    assert [path for path, _ in calls].count("/completion") == 1


@pytest.mark.asyncio
async def test_selected_context_over_budget_is_rejected_without_restoring_noisy_history(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, responses=[envelope(selection())])
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file, budget=1)
    assert caught.value.reason == "INVALID_SELECTION"
    assert [path for path, _ in calls].count("/completion") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("still_needed", [False, True])
async def test_older_history_request_expands_eight_to_sixteen_pairs_at_most_once(monkeypatch, token_file, still_needed):
    older = selection(fields=[], need_older_history=True)
    second = older if still_needed else selection(fields=[])
    calls, requests = install_transport(monkeypatch, responses=[envelope(older), envelope(second)])
    result = await select(token_file, messages=many_pairs(20))
    assert [attempt["window"] for attempt in result.metrics["attempts"]] == [8, 16]
    assert [path for path, _ in calls].count("/completion") == 2
    assert {field["sequence"] for field in requests[0]["history_fields"]} == set(range(25, 41))
    assert {field["sequence"] for field in requests[1]["history_fields"]} == set(range(9, 41))


@pytest.mark.asyncio
async def test_older_history_request_does_not_repeat_when_no_older_pairs_exist(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, responses=[envelope(selection(fields=[], need_older_history=True))])
    result = await select(token_file)
    assert len(result.metrics["attempts"]) == 1
    assert [path for path, _ in calls].count("/completion") == 1


@pytest.mark.asyncio
async def test_no_older_history_request_keeps_only_initial_eight_turn_window(monkeypatch, token_file):
    calls, requests = install_transport(monkeypatch)
    result = await select(token_file, messages=many_pairs(20))
    assert [attempt["window"] for attempt in result.metrics["attempts"]] == [8]
    assert [path for path, _ in calls].count("/completion") == 1
    assert {field["sequence"] for field in requests[0]["history_fields"]} == set(range(25, 41))


@pytest.mark.asyncio
async def test_invalid_reference_with_older_flag_is_rejected_without_window_retry(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch, responses=[envelope(selection(
        fields=["m404.text"], need_older_history=True))])
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file, messages=many_pairs(20))
    assert caught.value.reason == "INVALID_SELECTION"
    assert [path for path, _ in calls].count("/completion") == 1


@pytest.mark.asyncio
async def test_no_history_does_not_make_any_model_call(monkeypatch, token_file):
    calls, _ = install_transport(monkeypatch)
    result = await select(token_file, messages=[])
    assert result.history == [] and result.metrics["status"] == "NO_HISTORY"
    assert calls == []


@pytest.mark.asyncio
async def test_cancellation_propagates_without_retry_or_foreign_call(monkeypatch, token_file):
    entered = asyncio.Event()
    async def blocked(request):
        entered.set()
        await asyncio.Event().wait()
    calls, _ = install_transport(monkeypatch, completion_hook=blocked)
    task = asyncio.create_task(select(token_file))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [path for path, _ in calls] == ["/apply-template", "/tokenize", "/completion"]


@pytest.mark.asyncio
async def test_timeout_is_typed_failure_without_retry(monkeypatch, token_file):
    async def blocked(request):
        await asyncio.Event().wait()
    calls, _ = install_transport(monkeypatch, completion_hook=blocked)
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file, timeout=.01)
    assert caught.value.reason == "TIMEOUT"
    assert [path for path, _ in calls].count("/completion") == 1


@pytest.mark.asyncio
async def test_model_text_and_synthetic_token_never_enter_failure_diagnostics(monkeypatch, token_file):
    text = "synthetic-test-token-only MODEL_TEXT_MUST_NOT_BE_LOGGED https://invented.example/secret"
    install_transport(monkeypatch, responses=[envelope(content=text)])
    with pytest.raises(LocalRouterFailure) as caught:
        await select(token_file)
    diagnostics = json.dumps({"message": str(caught.value), "metrics": caught.value.metrics,
                              "failed_plans": caught.value.failed_plans})
    assert "synthetic-test-token-only" not in diagnostics
    assert "MODEL_TEXT_MUST_NOT_BE_LOGGED" not in diagnostics
    assert "invented.example" not in diagnostics
