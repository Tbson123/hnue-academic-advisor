import asyncio
import hashlib
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from app.services import local_router
from app.services.router_plan import validate_plan


def task(kind="CONTENT", request="Điều kiện học cải thiện", task_id="t1", **updates):
    return {"id": task_id, "kind": kind, "request": request, "selected_source_indexes": [],
            "scope": "SPECIFIC_QUESTION", "catalog_request": None, "depends_on_task_ids": []} | updates


def wire(tasks=(), clarifications=(), reply=""):
    return {"version": 2, "tasks": list(tasks), "clarifications": list(clarifications), "conversation_reply": reply}


def response(content, finish_reason="stop"):
    return httpx.Response(200, json={"choices": [{"finish_reason": finish_reason, "message": {
        "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)}}]})


REAL_CLIENT = httpx.AsyncClient


def transport(monkeypatch, handler):
    monkeypatch.setattr(local_router.httpx, "AsyncClient", lambda **kwargs:
        REAL_CLIENT(**kwargs, transport=httpx.MockTransport(handler)))


async def route(monkeypatch, content, message="câu hỏi", history=(), finish_reason="stop"):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return response(content, finish_reason)

    transport(monkeypatch, handler)
    with TemporaryDirectory() as folder:
        token_file = Path(folder) / "synthetic-token"
        token_file.write_text(secrets.token_hex(16))
        result, metrics = await local_router.route_local_conversation(
            "http://router.invalid", "m", message, list(history), 5, token_file)
    return result, metrics, seen


def test_prompt_is_exactly_what_the_model_was_trained_on():
    assert hashlib.sha256(local_router.system_prompt().encode()).hexdigest().startswith("f9ef4c6f7715")


@pytest.mark.asyncio
async def test_one_call_with_thinking_off_and_compact_context(monkeypatch):
    history = [{"role": "assistant", "content": {"summary": "Nguồn", "citations": [{"source_url": "https://example.org/a"}],
        "tool_calls": [{"output": "RAW_EVIDENCE_SENTINEL"}], "profile": {"secret": "PROFILE_SENTINEL"}}}]
    _, metrics, seen = await route(monkeypatch, wire([task()]), history=history)
    assert len(seen) == 1 and seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["response_format"]["json_schema"]["name"] == "RouterPlanV2"
    user = json.loads(seen[0]["messages"][1]["content"])
    assert set(user) == {"message", "history", "available_sources"}
    assert user["available_sources"] == [{"index": 1, "url": "https://example.org/a"}]
    text = json.dumps(seen[0], ensure_ascii=False)
    assert "RAW_EVIDENCE_SENTINEL" not in text and "PROFILE_SENTINEL" not in text and metrics["input_characters"] > 7844


@pytest.mark.asyncio
async def test_each_kind_maps_to_the_route(monkeypatch):
    result, _, _ = await route(monkeypatch, wire([task("FORM", "mẫu đơn", "a"), task("CONTENT", "thủ tục", "b")]))
    assert result.intent == "BUSINESS" and result.presentation == "IMAGES"
    assert [(s.query, s.search_intent) for s in result.search_requests] == [("mẫu đơn", "FORM"), ("thủ tục", "CONTENT")]
    result, _, _ = await route(monkeypatch, wire([task("LINK", "link cổng")]))
    assert result.search_requests[0].search_intent == "LINK" and result.presentation == "TEXT"


@pytest.mark.asyncio
async def test_records_only_goes_to_the_python_planner_without_search(monkeypatch):
    result, _, _ = await route(monkeypatch, wire([task("RECORDS", "tính GPA")]))
    assert result.intent == "BUSINESS" and not result.search_requests and result.presentation == "AUTO"


@pytest.mark.asyncio
async def test_catalog_keeps_its_request(monkeypatch):
    catalog = {"group": "FORMS", "query": "", "page": 2, "page_size": 10}
    result, _, _ = await route(monkeypatch, wire([task("CATALOG", "liệt kê mẫu", catalog_request=catalog)]))
    assert result.catalog_request.group == "FORMS" and result.catalog_request.page == 2 and not result.search_requests


@pytest.mark.asyncio
async def test_selected_whole_document_is_an_overview(monkeypatch):
    message = "tóm tắt https://example.org/a"
    result, _, _ = await route(monkeypatch, wire([task(selected_source_indexes=[1], scope="WHOLE_DOCUMENT")]), message)
    assert result.source_mode == "OVERVIEW" and result.source_urls == ["https://example.org/a"] and not result.search_requests


@pytest.mark.asyncio
async def test_clarification_pauses_the_turn_and_is_the_reply(monkeypatch):
    plan = wire([task(task_id="a"), task(task_id="b")], [{"question": "Bạn hỏi khóa nào?", "blocked_task_ids": ["a"]}])
    result, _, _ = await route(monkeypatch, plan)
    assert result.intent == "CONVERSATION" and result.reply == "Bạn hỏi khóa nào?" and not result.search_requests


@pytest.mark.asyncio
async def test_conversation_reply_needs_no_tools(monkeypatch):
    result, _, _ = await route(monkeypatch, wire(reply="Chào bạn"))
    assert result.intent == "CONVERSATION" and result.reply == "Chào bạn"


@pytest.mark.asyncio
async def test_more_than_four_searches_are_retried_instead_of_silently_capped(monkeypatch):
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await route(monkeypatch, wire([task(request=f"câu {n}", task_id=f"t{n}") for n in range(6)]))
    assert error.value.kind == "PLAN" and len(error.value.attempts) == 3
    assert error.value.reason == "ROUTE_REJECTED"


@pytest.mark.asyncio
@pytest.mark.parametrize("content,finish", [
    (wire([task(selected_source_indexes=[9])]), "stop"),
    (wire([task(request="xem https://invented.example/x")]), "stop"),
    ({"version": 1, "tasks": [], "clarifications": [], "conversation_reply": "x"}, "stop"),
    ("không phải JSON", "stop"),
    (wire([task()]), "length"),
])
async def test_invalid_output_exhausts_three_plan_attempts(monkeypatch, content, finish):
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await route(monkeypatch, content, finish_reason=finish)
    assert error.value.kind == "PLAN" and len(error.value.attempts) == 3
    assert len(error.value.failed_plans) == 3


@pytest.mark.asyncio
async def test_slow_server_times_out(monkeypatch, tmp_path):
    async def handler(request):
        await asyncio.sleep(1)
        return response(wire(reply="x"))

    transport(monkeypatch, handler)
    token_file = tmp_path / "synthetic-token"
    token_file.write_text(secrets.token_hex(16))
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await local_router.route_local_conversation("http://router.invalid", "m", "q", [], .01, token_file)
    assert error.value.kind == "CONNECTION" and error.value.reason == "TIMEOUT"
    assert len(error.value.attempts) == 3


def test_validate_plan_rejects_a_cycle():
    plan = wire([task(task_id="a", depends_on_task_ids=["b"]), task(task_id="b", depends_on_task_ids=["a"])])
    with pytest.raises(ValueError):
        validate_plan(plan, [])
