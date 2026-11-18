"""Context harness: preserve runtime outcomes, never infer task fulfilment."""
import json

import pytest

from app.services.conversation_memory import message_record
from app.services.conversation_routing import compact_context
from app.services.conversation_routing import BudgetedHistory
from app.services.context_harness import recall_history, attach_recall
from app.services.conversation_memory import estimate_token_upper_bound


@pytest.mark.parametrize('status', ['OK', 'UNKNOWN', 'NEEDS_INPUT', 'ERROR', 'CANCELLED', 'AI_UNAVAILABLE'])
def test_runtime_outcome_survives_snapshot_and_repeated_compaction(status):
    payload = {'status': status, 'request_id': 'synthetic-request', 'summary': '',
               'sections': [{'title': 'Nội dung đã gửi', 'content': 'VISIBLE_BODY'}],
               'missing_inputs': ['Không được coi cảnh báo nguồn là câu hỏi chờ.'],
               'tool_calls': [{'output': 'HIDDEN_TRACE'}],
               'confirmation_token': 'HIDDEN_CREDENTIAL'}
    projected = message_record(2, 'assistant', payload)
    history = [{'role': 'user', 'content': 'Câu hỏi trước'},
               {'role': 'assistant', 'content': projected['content']}]
    once = compact_context(history)
    twice = compact_context(once)
    assert once == twice
    assert once[-1]['content']['turn_state'] == {
        'response_status': status, 'reply_delivered': True,
        'task_fulfilment': 'NOT_INFERRED',
    }
    serialized = json.dumps(once, ensure_ascii=False)
    assert 'HIDDEN_TRACE' not in serialized and 'HIDDEN_CREDENTIAL' not in serialized
    assert 'VISIBLE_BODY' not in serialized
    assert 'cảnh báo nguồn' not in serialized


def test_unknown_legacy_payload_does_not_claim_a_successful_or_pending_task():
    record = message_record(2, 'assistant', {'summary': 'Bản cũ thiếu trạng thái'})
    history = compact_context([{'role': 'assistant', 'content': record['content']}])
    assert 'turn_state' not in history[0]['content']


def recall_fixture():
    records = []
    for i, (question, title, url) in enumerate([
        ('Mình chọn hướng dẫn gia hạn sách thư viện, chưa cần tra.', 'Gia hạn sách thư viện', 'https://example.org/library'),
        ('Nói về học phí học kỳ hai.', 'Học phí học kỳ hai', 'https://example.org/fees'),
        ('Chuyển sang điều kiện xét học bổng.', 'Học bổng', 'https://example.org/scholarship'),
        ('Bạn có khỏe không?', '', ''),
        ('Mình đang ghi chú cách trình bày.', '', ''),
        ('Chờ mình một lát.', '', ''),
    ]):
        records.extend([
            message_record(2*i+1, 'user', question),
            message_record(2*i+2, 'assistant', {'status': 'OK', 'summary': title,
                'citations': [{'source_url': url}] if url else [],
                'tool_calls': [{'output': 'HIDDEN_RESULT'}]}),
        ])
    return {'history_revision': 6, 'messages': records, 'message_count': 12}, BudgetedHistory([
        {'role': x['role'], 'content': x['content'], 'sequence': x['sequence']} for x in records[-6:]])


def test_recall_returns_original_same_snapshot_candidates_and_fits_budget():
    snapshot, history = recall_fixture()
    query = 'Bài hướng dẫn gia hạn sách thư viện mình chọn có địa chỉ nào?'
    result = recall_history(snapshot, history, query,
        clarification_requests=['Bạn đã chọn bài hướng dẫn gia hạn sách thư viện nào?'],
        expected_revision=6)
    assert result.metrics['status'] == 'READY'
    assert result.note['content']['source_urls'] == ['https://example.org/library']
    assert [r['sequence'] for r in result.metrics['references']] == [1, 2]
    assert result.metrics['references'][0]['content_hash'] == snapshot['messages'][0]['content_hash']
    compact = compact_context(result.history)
    assert compact_context(compact) == compact
    assert compact[0]['content']['memory_kind'] == 'history_recall'
    assert 'NOT_SELECTED' in compact[0]['content']['summary']
    assert 'HIDDEN_RESULT' not in json.dumps(compact)
    assert estimate_token_upper_bound(result.history) <= 6000
    assert result.history[-6:] == history


@pytest.mark.parametrize('change,status', [('revision', 'STALE'), ('no-clarification', 'NOT_REQUESTED')])
def test_recall_is_not_automatic_and_refuses_stale_history(change, status):
    snapshot, history = recall_fixture()
    result = recall_history(snapshot, history, 'gia hạn sách thư viện',
        clarification_requests=[] if change == 'no-clarification' else ['Bài nào?'],
        expected_revision=7 if change == 'revision' else 6)
    assert result.metrics['status'] == status and result.note is None
    assert result.history is history


def test_recall_does_not_read_another_store_or_invent_a_match():
    snapshot, history = recall_fixture()
    empty = {**snapshot, 'messages': snapshot['messages'][-6:]}
    result = recall_history(empty, history, 'gia hạn sách thư viện',
        clarification_requests=['bài nào?'], expected_revision=6)
    assert result.note is None and result.metrics['status'] == 'NO_OLDER_EXCHANGES'


def test_recall_does_not_drop_partial_recent_pairs_to_fit():
    snapshot, history = recall_fixture()
    note = {'role': 'assistant', 'content': {'memory_kind': 'history_recall', 'summary': 'x'*1000}}
    assert attach_recall(history, note, 512) is None


def test_sequence_is_not_attached_to_previous_message_when_invalid_content_skipped():
    history = [{'role': 'assistant', 'content': {'summary': 'Trước đó'}, 'sequence': 2},
               {'role': 'user', 'content': {}, 'sequence': 3}]
    assert compact_context(history)[-1]['sequence'] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['BUSINESS', 'CONVERSATION', 'ERROR'])
async def test_context_guard_requires_review_for_disagreement_and_unavailable_probe(mode):
    from app.services.context_harness import guard_context_route
    from app.services.conversation_routing import DialogueRoute
    from app.services.local_router import LocalRouterFailure
    route = DialogueRoute(intent='BUSINESS')
    metrics = {'attempts': 1, 'duration_ms': 12, 'input_characters': 100,
               '_clarifications': [], 'attempt_results': []}
    async def probe():
        if mode == 'ERROR':
            raise LocalRouterFailure('CONNECTION', 'TIMEOUT', [], [],
                {'attempts': 1, 'duration_ms': 10})
        return DialogueRoute(intent=mode, reply='Chỉ xác nhận.' if mode == 'CONVERSATION' else ''), {
            'attempts': 1, 'duration_ms': 10}
    if mode == 'BUSINESS':
        result = await guard_context_route(route, metrics, probe_current=probe)
        assert result['context_guard']['status'] == 'SAME_MODE'
        assert result['attempts'] == 2 and result['duration_ms'] == 22
    else:
        with pytest.raises(LocalRouterFailure) as caught:
            await guard_context_route(route, metrics, probe_current=probe)
        assert caught.value.kind == 'CONTEXT_REVIEW'
        assert caught.value.metrics['attempts'] == 2
        assert '_clarifications' not in caught.value.metrics
