"""Budgeted dialogue context with synthetic chats and injected model doubles only."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.session_store import AdvisorSessionStore
from app.core.database import Base
from app.models.entities import AppUser
from app.services.conversation_memory import estimate_token_upper_bound, summary_context
from app.services.conversation_routing import compact_context
from app.services.conversations import ConversationRepository
from app.services.dialogue_context import (
    ContextBudgetError, bounded_history, ensure_input_budget, prepare_dialogue_context,
)


SELECTED_URL = "https://example.org/policy/selected-original"
HIDDEN_TRACE = "SYNTHETIC_TOOL_LOG_MUST_NOT_ENTER_CONTEXT"
HIDDEN_IMAGE = "SYNTHETIC_IMAGE_MUST_NOT_ENTER_CONTEXT"


def settings(**overrides):
    values = dict(conversation_router_history_tokens=3000,
                  conversation_answer_history_tokens=7000,
                  conversation_summary_input_tokens=32000,
                  conversation_summary_timeout_seconds=1)
    return SimpleNamespace(**(values | overrides))


def answer(index):
    return {
        "request_id": f"context-request-{index}", "status": "OK",
        "summary": f"Phản hồi tổng hợp {index}", "sections": [], "missing_inputs": [],
        "citations": [{"source_url": "https://example.org/policy/first"},
                      {"source_url": SELECTED_URL}],
        "tool_calls": [{"name": "search_official_documents", "output": HIDDEN_TRACE}],
        "result_blocks": [{"data": HIDDEN_TRACE}],
        "presentation_blocks": [{"type": "source_table", "title": "Ảnh tài liệu",
                                 "images": [{"url": HIDDEN_IMAGE}]}],
    }


def append(store, text, session_id="chat"):
    index = store.memory_snapshot(session_id)["message_count"] // 2
    store.add_exchange(session_id, text, answer(index))


def seed(store, session_id="chat"):
    for index in range(6):
        append(store, f"Chỉ hỏi quy định CNTT, không chuyển ngành; lượt cũ {index}: " + "x" * 900,
               session_id)
    append(store, "Câu gần nhất thứ nhất.", session_id)
    append(store, "Câu gần nhất thứ hai.", session_id)
    append(store, "Giữ nguyên toàn bộ câu này: " + "đầy đủ " * 90, session_id)


def reference(message):
    return {"sequence": message["sequence"], "content_hash": message["content_hash"]}


def draft(request):
    if request["previous_summary"] is not None:
        return deepcopy(request["previous_summary"])
    user = next(message for message in request["messages"] if message["role"] == "user")
    source = next(message for message in request["messages"] if message["source_urls"])
    return {
        "version": 1,
        "goals": [{"text": "Tra cứu quy định cho ngành CNTT.", "references": [reference(user)]}],
        "constraints": [{"text": "Không chuyển sang ngành khác.", "references": [reference(user)]}],
        "open_questions": [],
        "selected_sources": [{"reference": reference(source), "source_index": 2}],
    }


@pytest.fixture
def store():
    value = AdvisorSessionStore()
    value.create("chat")
    value.set_summary_consent("chat", True)
    return value


@pytest.fixture
def repository(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'dialogue-context.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add_all([AppUser(id=owner, username=f"context-owner-{owner}", password_hash="synthetic")
                    for owner in (1, 2)])
    yield ConversationRepository(factory), factory
    engine.dispose()


@pytest.mark.asyncio
async def test_long_chat_uses_summary_and_preserves_complete_recent_users_without_evidence_logs(store):
    seed(store)
    original = store.memory_snapshot("chat")
    received = []

    async def summarize(request):
        received.append(deepcopy(request))
        return draft(request)

    context = await prepare_dialogue_context(store, "chat", settings(), summarize=summarize)
    assert context.metrics["summary_status"] == "UPDATED"
    assert context.metrics["covered_sequence"] == 12
    assert len(received) == 1
    request = received[0]
    assert [message["sequence"] for message in request["messages"]] == list(range(1, 13))
    assert request["messages"][0] == original["messages"][0]
    assert all(message["sequence"] <= original["message_count"] - 6
               for message in request["messages"])
    recent_users = [message["content"] for message in original["messages"][-6:]
                    if message["role"] == "user"]
    assert len(recent_users[-1]) > 500
    for history, budget in [(context.router_history, 3000), (context.answer_history, 7000)]:
        assert estimate_token_upper_bound(history) <= budget
        assert [message["content"] for message in history if message["role"] == "user"][-3:] == recent_users
        assert history[0]["content"]["memory_kind"] == "conversation_summary"
        assert history[0]["content"]["source_urls"] == [SELECTED_URL]
    projected = json.dumps([request, context.router_history, context.answer_history], ensure_ascii=False)
    assert HIDDEN_TRACE not in projected and HIDDEN_IMAGE not in projected
    assert '"tool_calls"' not in projected and '"images"' not in projected
    assert store.memory_snapshot("chat")["messages"] == original["messages"]


@pytest.mark.asyncio
async def test_summary_persists_across_store_restart_and_is_not_regenerated_every_turn(repository):
    repo, factory = repository
    first = AdvisorSessionStore(repo)
    first.create("chat", owner_user_id=1)
    first.set_summary_consent("chat", True)
    seed(first)
    calls = []

    async def summarize(request):
        calls.append(deepcopy(request))
        return draft(request)

    initial = await prepare_dialogue_context(first, "chat", settings(), summarize=summarize)
    persisted = repo.memory_snapshot("chat", 1)
    restarted = AdvisorSessionStore(ConversationRepository(factory))
    restarted.create("chat", owner_user_id=1)
    reused = await prepare_dialogue_context(restarted, "chat", settings(), summarize=summarize)
    append(restarted, "Tiếp tục đúng phạm vi đó.")
    next_turn = await prepare_dialogue_context(restarted, "chat", settings(), summarize=summarize)
    assert len(calls) == 1
    assert initial.metrics["summary_status"] == "UPDATED"
    assert reused.metrics["summary_status"] == next_turn.metrics["summary_status"] == "REUSED"
    assert repo.memory_snapshot("chat", 1)["summary"] == persisted["summary"]
    assert repo.memory_snapshot("chat", 1)["summary_version"] == persisted["summary_version"]
    assert next_turn.router_history[-2]["content"] == "Tiếp tục đúng phạm vi đó."


@pytest.mark.asyncio
async def test_incremental_update_receives_previous_summary_and_only_new_older_pairs(store):
    seed(store)
    calls = []

    async def summarize(request):
        calls.append(deepcopy(request))
        return draft(request)

    await prepare_dialogue_context(store, "chat", settings(), summarize=summarize)
    previous = store.memory_snapshot("chat")
    for index in range(6):
        append(store, f"Thông tin tiếp nối {index}: " + "y" * 900)
    for index in range(3):
        append(store, f"Câu tiếp nối ngắn {index}.")
    context = await prepare_dialogue_context(store, "chat", settings(), summarize=summarize)
    assert len(calls) == 2
    assert calls[-1]["previous_summary"] == previous["summary"]
    assert calls[-1]["messages"][0]["sequence"] == previous["covered_sequence"] + 1
    assert all(message["sequence"] > previous["covered_sequence"] for message in calls[-1]["messages"])
    assert calls[-1]["covered_sequence"] == store.memory_snapshot("chat")["message_count"] - 6
    assert context.metrics["summary_version"] == previous["summary_version"] + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["edit", "cancel"])
async def test_summary_finishing_after_edit_or_cancel_is_discarded(store, change):
    seed(store)
    started, release = asyncio.Event(), asyncio.Event()

    async def summarize(request):
        started.set()
        await release.wait()
        return draft(request)

    with store.turn_context("chat"):
        task = asyncio.create_task(prepare_dialogue_context(store, "chat", settings(), summarize=summarize))
        await asyncio.wait_for(started.wait(), timeout=1)
        if change == "edit":
            store.rewind("chat", 3, "context-request-8")
        else:
            store.cancel_turn("chat")
        release.set()
        context = await asyncio.wait_for(task, timeout=1)
    assert context.metrics["summary_status"] == "STALE_DISCARDED"
    assert store.memory_snapshot("chat")["summary"] is None
    assert not any(isinstance(message["content"], dict)
                   and message["content"].get("memory_kind") == "conversation_summary"
                   for message in context.router_history)
    if change == "edit":
        assert store.memory_snapshot("chat")["message_count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "malformed", "empty-object", "stale-reference", "invented-url", "timeout"])
async def test_summary_failure_keeps_prior_valid_memory(store, failure):
    seed(store)

    async def initial_summary(request):
        return draft(request)

    await prepare_dialogue_context(store, "chat", settings(), summarize=initial_summary)
    previous = store.memory_snapshot("chat")
    for index in range(4):
        append(store, f"Nội dung bổ sung {index}: " + "z" * 900)
    attempts = []

    async def failing_summary(request):
        attempts.append(request)
        if failure == "exception":
            raise RuntimeError("synthetic summary failure")
        if failure == "timeout":
            await asyncio.Future()
        if failure == "empty-object":
            return {}
        result = draft(request)
        if failure == "malformed":
            result["goals"][0]["references"] = []
        elif failure == "stale-reference":
            result["goals"][0]["references"][0]["content_hash"] = "0" * 64
        else:
            result["goals"][0]["text"] = "Tài liệu https://invented.invalid/policy"
        return result

    context = await prepare_dialogue_context(store, "chat",
        settings(conversation_summary_timeout_seconds=0.02), summarize=failing_summary)
    current = store.memory_snapshot("chat")
    assert len(attempts) == 1
    assert context.metrics["summary_status"] == ("TIMEOUT" if failure == "timeout" else "FAILED")
    assert current["summary"] == previous["summary"]
    assert current["summary_version"] == previous["summary_version"]
    assert current["covered_sequence"] == previous["covered_sequence"]


@pytest.mark.asyncio
async def test_no_summarizer_means_no_implicit_external_call_or_invented_memory(store):
    seed(store)
    before = store.memory_snapshot("chat")
    context = await prepare_dialogue_context(store, "chat", settings())
    assert context.metrics["summary_status"] == "SUMMARIZER_NOT_ENABLED"
    assert store.memory_snapshot("chat") == before
    assert context.metrics["router_context_tokens_upper_bound"] <= 3000
    assert context.metrics['uncovered_omitted_messages'] > 0
    assert 'Một phần lịch sử cũ' in context.router_history[0]['content']
    assert 'hãy hỏi người dùng làm rõ' in context.router_history[0]['content']


@pytest.mark.asyncio
async def test_summary_cannot_leak_to_another_owner_or_another_chat(repository):
    repo, _ = repository
    owner = AdvisorSessionStore(repo)
    owner.create("chat", owner_user_id=1)
    owner.set_summary_consent("chat", True)
    seed(owner)

    async def summarize(request):
        return draft(request)

    await prepare_dialogue_context(owner, "chat", settings(), summarize=summarize)
    assert repo.memory_snapshot("chat", 1)["summary"] is not None
    outsider = AdvisorSessionStore(repo)
    assert not outsider.authorize("chat", 2)
    with pytest.raises(PermissionError):
        outsider.create("chat", owner_user_id=2)
    with pytest.raises(PermissionError):
        repo.memory_snapshot("chat", 2)
    for session_id, user_id in [("same-owner-new-chat", 1), ("other-owner-new-chat", 2)]:
        owner.create(session_id, owner_user_id=user_id)
        fresh = await prepare_dialogue_context(owner, session_id, settings())
        assert fresh.router_history == fresh.answer_history == []
        assert repo.memory_snapshot(session_id, user_id)["summary"] is None


@pytest.mark.asyncio
async def test_compaction_keeps_memory_outside_last_six_and_original_selected_source(store):
    seed(store)

    async def summarize(request):
        return draft(request)

    await prepare_dialogue_context(store, "chat", settings(), summarize=summarize)
    memory = summary_context(store.memory_snapshot("chat"))
    history = store.history("chat", limit=100)
    compact = compact_context([memory, *history])
    assert len(history) > 6 and len(compact) == 7
    assert compact[0]["content"]["memory_kind"] == "conversation_summary"
    assert compact[0]["content"]["source_urls"] == [SELECTED_URL]
    assert compact[-2]["content"] == history[-2]["content"]
    assert HIDDEN_TRACE not in json.dumps(compact) and HIDDEN_IMAGE not in json.dumps(compact)


def test_current_message_is_counted_in_full_and_excess_input_is_rejected_instead_of_truncated():
    current = "Câu hiện tại phải được giữ nguyên: " + "đủ ý " * 1000
    payload = {"message": current, "history": []}
    expected = estimate_token_upper_bound("system") + estimate_token_upper_bound(payload) + 512
    assert ensure_input_budget("system", payload, expected) == expected
    with pytest.raises(ContextBudgetError):
        ensure_input_budget("system", payload, expected - 1)
    assert payload["message"] == current


def test_history_budget_removes_whole_old_pairs_without_cutting_the_latest_user(store):
    seed(store)
    snapshot = store.memory_snapshot("chat")
    history, omitted = bounded_history(snapshot["messages"], None, 2000, recent_limit=12)
    expected_user = snapshot["messages"][-2]["content"]
    assert history[-2] == {"role": "user", "content": expected_user,
                           "sequence": snapshot["messages"][-2]["sequence"]}
    assert omitted % 2 == 0 and omitted > 0
    assert estimate_token_upper_bound(history) <= 2000


@pytest.mark.asyncio
async def test_history_that_fits_is_not_cut_again_at_three_pairs(store):
    for index in range(5):
        append(store, f'Câu hỏi ngắn {index}')
    snapshot = store.memory_snapshot('chat')
    context = await prepare_dialogue_context(store, 'chat', settings(conversation_router_history_tokens=20000))
    assert context.metrics['summary_status'] == 'NOT_NEEDED'
    assert context.metrics['omitted_messages'] == 0
    assert len(context.router_history) == 10
    repacked = compact_context(context.router_history)
    assert len(repacked) == 10
    assert repacked[0]['content'] == snapshot['messages'][0]['content']


def test_repacking_keeps_visible_titles_catalog_and_finalizer_form_titles():
    from app.agents.advisor import _conversation_for_finalizer
    from app.services.conversation_memory import message_record
    raw = answer(0)
    raw['sections'] = [{'title': 'Hai tài liệu được tìm thấy', 'content': HIDDEN_TRACE}]
    raw['presentation_blocks'].append({'type': 'catalog', 'catalog': {
        'group': 'FORMS', 'query': None, 'page': 1, 'pages': 2,
        'items': [{'title': 'Đơn thứ nhất', 'source_url': SELECTED_URL}]}})
    projected = message_record(2, 'assistant', raw)
    first = compact_context([{'role': 'assistant', 'content': {
        **projected['content'], 'source_urls': projected['source_urls']}}])
    assert compact_context(first) == first
    assert first[0]['content']['section_titles'] == ['Hai tài liệu được tìm thấy']
    assert first[0]['content']['catalog']['items'][0]['source_url'] == SELECTED_URL
    finalized = _conversation_for_finalizer([{'role': 'assistant', 'content': projected['content']}])
    assert finalized[0]['content']['form_previews'] == [{'title': 'Ảnh tài liệu'}]
    assert HIDDEN_IMAGE not in json.dumps(finalized)


@pytest.mark.asyncio
async def test_injected_summarizer_is_never_called_if_chat_consent_is_off():
    store = AdvisorSessionStore()
    store.create('chat')
    seed(store)
    async def forbidden(request):
        raise AssertionError('No consent for external summarization')
    context = await prepare_dialogue_context(store, 'chat', settings(), summarize=forbidden)
    assert context.metrics['summary_status'] == 'SUMMARIZER_NOT_ENABLED'
    assert store.memory_snapshot('chat')['summary'] is None
