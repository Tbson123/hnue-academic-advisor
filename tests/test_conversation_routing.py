import asyncio
import json
from time import perf_counter

import pytest
from pydantic import ValidationError

from app.services.conversation_routing import (
    DialogueRoute, ROUTING_PROMPT, compact_context, route_conversation,
)


class FakeModel:
    def __init__(self, *results):
        self.results = iter(results)
        self.calls = []
        self.schemas = []

    def with_structured_output(self, schema, method=None):
        self.schemas.append((schema, method))
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result


class ServiceError(Exception):
    def __init__(self, code):
        self.code = code


@pytest.mark.parametrize("invalid", [
    {"intent": "CONVERSATION"},
    {"intent": "CONVERSATION", "reply": " \n "},
    {"intent": "BUSINESS", "reply": "Tôi đã tìm nguồn"},
    {"intent": "BUSINESS", "reply": " "},
    {"intent": "BUSINESS", "steps": []},
    {"intent": "SOURCE_CONTENT"},
    {"intent": "CONVERSATION", "reply": "a" * 2001},
])
def test_route_contract_rejects_empty_dialogue_and_business_free_text(invalid):
    with pytest.raises(ValidationError):
        DialogueRoute.model_validate(invalid)


def test_context_keeps_followup_titles_without_evidence_or_private_metadata():
    history = [{"role": "user", "content": "old-turn"}] * 8 + [
        {"role": "user", "content": "Tìm mẫu chuyển điểm nhé"},
        {"role": "assistant", "content": {
            "summary": "Đã tìm thấy mẫu đơn.",
            "sections": [{"title": "Mẫu chuyển điểm", "content": "SECTION_BODY_SENTINEL",
                          "items": ["SECTION_ITEM_SENTINEL"]}],
            "presentation_blocks": [{"type": "source_table", "title": "Mẫu đã mở",
                                     "form_template_id": "SOURCE_ID_SENTINEL",
                                     "images": ["IMAGE_BYTES_SENTINEL"]}],
            "tool_calls": [{"output": "RAW_TOOL_SENTINEL"}],
            "result_blocks": [{"data": "TRANSCRIPT_SENTINEL"}],
            "citations": ["CITATION_SENTINEL"],
            "profile": {"phone": "PROFILE_METADATA_SENTINEL"},
            "missing_inputs": ["MISSING_INPUT_SENTINEL"],
        }},
        {"role": "tool", "content": "TOOL_ROLE_SENTINEL"},
        {"role": "user", "content": "Giờ mở mẫu đó kiểu gì?"},
    ]
    compact = compact_context(history)
    encoded = json.dumps(compact, ensure_ascii=False)
    assert len(compact) == 6
    assert "Giờ mở mẫu đó kiểu gì?" in encoded
    assert "Tìm mẫu chuyển điểm nhé" in encoded
    assert "SENTINEL" not in encoded
    assert compact[-2]["content"] == {
        "summary": "Đã tìm thấy mẫu đơn.",
        "section_titles": ["Mẫu chuyển điểm"],
        "form_previews": [{"title": "Mẫu đã mở"}],
    }


def test_context_supports_existing_finalizer_format_and_bounds_each_part():
    history = [
        {"role": "user", "content": "u" * 3000},
        {"role": "assistant", "content": {
            "summary": "s" * 900,
            "sections": [{"title": "t" * 200, "items": ["excluded"]}] * 10,
            "form_previews": [{"title": "p" * 300, "supports_filling": False}] * 12,
        }},
        {"role": "assistant", "content": "a" * 900},
    ]
    compact = compact_context(history)
    # User conditions are preserved verbatim; dialogue_context bounds whole turns.
    assert compact[0]["content"] == "u" * 3000
    answer = compact[1]["content"]
    assert len(answer["summary"]) == len(compact[2]["content"]) == 500
    assert answer["section_titles"] == ["t" * 120] * 6
    assert answer["form_previews"] == [{"title": "p" * 200}] * 8


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [
    {"intent": "CONVERSATION", "reply": "Mình đây, bạn cứ nói nhé."},
    DialogueRoute(intent="BUSINESS"),
])
async def test_one_structured_call_receives_message_and_only_compact_context(route):
    model = FakeModel(route)
    actual, metadata = await route_conversation(model, ".heloo", [], 1)
    assert actual == DialogueRoute.model_validate(route)
    assert model.schemas == [(DialogueRoute, "json_schema")]
    assert len(model.calls) == 1
    messages = model.calls[0]
    assert messages[0].content == ROUTING_PROMPT
    assert json.loads(messages[1].content) == {"message": ".heloo", "history": []}
    assert metadata["duration_ms"] >= 0
    assert metadata["input_characters"] == sum(len(message.content) for message in messages)
    assert set(metadata) == {"duration_ms", "input_characters"}


@pytest.mark.asyncio
async def test_invalid_route_is_rejected_without_repair_or_business_fallback():
    model = FakeModel({"intent": "BUSINESS", "reply": "unsupported reply"})
    with pytest.raises(ValidationError):
        await route_conversation(model, "question", [], 1)
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_service_unavailable_is_retried_once_with_same_messages():
    model = FakeModel(ServiceError(503), {"intent": "BUSINESS"})
    route, _ = await route_conversation(model, "question", [], 1)
    assert route.intent == "BUSINESS"
    assert len(model.calls) == 2 and model.calls[0] is model.calls[1]


@pytest.mark.asyncio
async def test_retry_delay_is_inside_the_original_timeout_budget():
    model = FakeModel(ServiceError(503), {"intent": "BUSINESS"})
    started = perf_counter()
    with pytest.raises(TimeoutError):
        await route_conversation(model, "question", [], .03)
    assert perf_counter() - started < .3
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_quota_error_is_not_retried():
    model = FakeModel(ServiceError(429))
    with pytest.raises(ServiceError) as error:
        await route_conversation(model, "question", [], 1)
    assert error.value.code == 429
    assert len(model.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_timeout_and_cancellation_stop_the_active_model_call(timeout):
    entered, stopped = asyncio.Event(), asyncio.Event()
    model = FakeModel()

    async def blocked(messages):
        model.calls.append(messages)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    model.ainvoke = blocked
    task = asyncio.create_task(route_conversation(model, "hello", [], .03 if timeout else 1))
    await entered.wait()
    if not timeout:
        task.cancel()
    with pytest.raises(TimeoutError if timeout else asyncio.CancelledError):
        await task
    assert stopped.is_set()
    assert len(model.calls) == 1


@pytest.mark.parametrize("value", [0, -1, 61])
def test_routing_timeout_configuration_is_bounded(value):
    from app.core.config import Settings
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_routing_timeout_seconds=value)


def test_router_model_has_separate_lightweight_default():
    from app.core.config import Settings
    config = Settings(_env_file=None)
    assert config.gemini_routing_model == "gemini-3.1-flash-lite"
    assert config.gemini_model == "gemini-3.1-flash-lite"
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_routing_model="")
