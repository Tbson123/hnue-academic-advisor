"""Synthetic transport tests; none of these assert real Qwen semantic accuracy."""
import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from app.services import local_router
from tests.test_local_router import task, wire
from tests.test_local_router_runtime import local_runtime
from tests.test_rag_chat import db_session as make_db_session


@pytest.fixture
def db_session():
    with make_db_session() as database:
        yield database


def native(content, scale=1.0, **updates):
    return httpx.Response(200, json={
        'content': json.dumps(content, ensure_ascii=False), 'stop': True, 'stop_type': 'eos',
        'truncated': False, 'generation_settings': {'lora': [{'id': 0, 'scale': scale}]}, **updates})


def install(monkeypatch, handler):
    original = httpx.AsyncClient

    async def server(request):
        data = json.loads(request.content)
        if request.url.path == '/apply-template':
            return httpx.Response(200, json={'prompt': json.dumps(data['messages'], ensure_ascii=False)})
        if request.url.path == '/tokenize':
            return httpx.Response(200, json={'tokens': [1] * 1000})
        assert request.url.path == '/completion'
        result = handler(request, data)
        return await result if hasattr(result, '__await__') else result

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kwargs:
        original(**kwargs, transport=httpx.MockTransport(server)))


@pytest.mark.asyncio
async def test_finetuned_native_plan_preserves_all_queries_and_confirms_adapter(monkeypatch, tmp_path):
    key = tmp_path / 'synthetic-token'
    key.write_text('synthetic-local-secret')
    requests = []
    plan = wire([task('FORM', 'Tìm mẫu đơn xin nghỉ học tạm thời', 'a'),
                 task('CONTENT', 'Quy trình xin nghỉ học tạm thời', 'b')])
    def handler(request, data):
        requests.append(data)
        assert data['lora'] == [{'id': 0, 'scale': 1.0}]
        assert data['cache_prompt'] is False
        assert json.loads(data['prompt'])[1]['content'].find('Không điền đơn') >= 0
        return native(plan)
    install(monkeypatch, handler)
    route, metrics = await local_router.route_local_conversation('http://router.invalid', 'm',
        'Tìm mẫu và thủ tục. Không điền đơn.', [], 1, key, input_token_limit=8192,
        python_dispatch=True, adapter_id=0)
    assert len(requests) == 1 and route.intent == 'BUSINESS'
    assert [q['search_intent'] for q in metrics['_context_queries']] == ['FORM', 'CONTENT']
    assert metrics['adapter_scale'] == 1.0 and metrics['adapter_confirmed'] is True


@pytest.mark.asyncio
async def test_native_router_never_accepts_a_base_response_as_finetuned(monkeypatch, tmp_path):
    key = tmp_path / 'synthetic-token'
    key.write_text('synthetic-local-secret')
    install(monkeypatch, lambda req, data: native(wire(reply='Chào bạn.'), scale=0.0))
    with pytest.raises(local_router.LocalRouterFailure) as failure:
        await local_router.route_local_conversation('http://router.invalid', 'm', 'Chào.', [],
            1, key, input_token_limit=8192, adapter_id=0)
    assert failure.value.reason == 'FINETUNED_ADAPTER_NOT_CONFIRMED'
    assert len(failure.value.attempts) == 3


def enable(config):
    config.local_router_context_selection = True
    config.local_router_context_relations = False  # This file pins the IDs-only control path.
    config.local_router_context_timeout_seconds = 1
    config.conversation_context_selection = True  # Must not call legacy Gemini selector.
    config.conversation_context_guard = True  # Must not enable its Gemini recovery.
    config.google_api_key = 'synthetic-configured-but-forbidden'
    config.gemini_model = 'synthetic-answer-model'
    config.gemini_routing_model = 'synthetic-forbidden-router'


def seed(session_id):
    session_store.create(session_id)
    session_store.set_summary_consent(session_id, True)
    session_store.add_exchange(session_id, 'Tôi hỏi học phí K74, không lấy K73.', {
        'request_id': 'synthetic-old', 'status': 'OK', 'summary': 'LONG_ANSWER_MUST_NOT_BE_SENT',
        'tool_calls': [{'name': '__intent_route__', 'arguments': {'provider': 'local'},
            'output': {'status': 'OK', 'context_queries': [
                {'search_intent': 'CONTENT', 'query': 'Học phí K74, loại trừ K73'}]}}],
        'citations': [{'document_title': 'Thông báo học phí', 'source_url': 'https://example.org/fee',
                       'excerpt': 'RAW_CHUNK_MUST_NOT_BE_SENT'}]})


@pytest.mark.asyncio
@pytest.mark.parametrize('relations', [False, True])
async def test_base_selects_then_ft_routes_without_summary_or_cloud(monkeypatch, local_runtime, db_session, relations):
    enable(local_runtime)
    local_runtime.local_router_context_relations = relations
    session_id = uuid4().hex
    seed(session_id)
    original = session_store.history(session_id)
    calls = []
    def handler(request, data):
        calls.append(data)
        model_input = json.loads(json.loads(data['prompt'])[1]['content'])
        text = json.dumps(model_input, ensure_ascii=False)
        assert 'LONG_ANSWER_MUST_NOT_BE_SENT' not in text
        assert 'RAW_CHUNK_MUST_NOT_BE_SENT' not in text
        if len(calls) == 1:
            assert data['lora'][0]['scale'] == 0.0
            assert model_input['current_message'] == 'Cảm ơn bạn nhé.'
            assert 'Học phí K74, loại trừ K73' in text
            selected = ({'references': [], 'need_older_history': False} if relations else
                        {'field_ids': [], 'source_ids': [], 'need_older_history': False})
            return native(selected, scale=0.0)
        assert data['lora'][0]['scale'] == 1.0
        expected = {'message': 'Cảm ơn bạn nhé.', 'history': [], 'available_sources': []}
        if relations:
            expected.update(context_relations=[], unresolved_context=False)
        assert model_input == expected
        return native(wire(reply='Không có gì nhé.'))
    install(monkeypatch, handler)
    answer = await advisor.answer('Cảm ơn bạn nhé.', None, db_session, session_id)
    assert answer.status == 'OK' and answer.intent == 'conversation'
    assert len(calls) == 2
    assert session_store.history(session_id)[:2] == original
    assert all(t['arguments'].get('provider') != 'gemini' for t in answer.tool_calls)
    assert answer.tool_calls[-1]['arguments']['conversation_context']['summary_status'] == 'DISABLED_FOR_LOCAL_CONTEXT'


@pytest.mark.asyncio
async def test_selector_failure_is_not_sent_to_configured_cloud(monkeypatch, local_runtime, db_session):
    enable(local_runtime)
    session_id = uuid4().hex
    seed(session_id)
    calls = []
    def handler(request, data):
        calls.append(data)
        return native({'field_ids': [], 'source_ids': [], 'need_older_history': False}, scale=1.0)
    install(monkeypatch, handler)
    answer = await advisor.answer('Hạn đóng là ngày nào?', None, db_session, session_id)
    assert answer.status == 'AI_UNAVAILABLE' and len(calls) == 1
    assert all(t['arguments'].get('provider') != 'gemini' for t in answer.tool_calls)
    assert any(t.get('output', {}).get('failure_kind') == 'CONTEXT_SELECTION' for t in answer.tool_calls)


@pytest.mark.asyncio
async def test_changed_history_discards_selection_before_finetuned_generation(monkeypatch, local_runtime, db_session):
    enable(local_runtime)
    session_id = uuid4().hex
    seed(session_id)
    calls = []
    def handler(request, data):
        calls.append(data)
        session_store.cancel_turn(session_id, persist_memory=False)
        return native({'field_ids': [], 'source_ids': [], 'need_older_history': False}, scale=0.0)
    install(monkeypatch, handler)
    with pytest.raises(asyncio.CancelledError):
        await advisor.answer('Hạn đóng là ngày nào?', None, db_session, session_id)
    assert len(calls) == 1
    assert len(session_store.history(session_id)) == 2


@pytest.mark.asyncio
async def test_revision_change_during_finetuned_router_discards_stale_plan(monkeypatch, local_runtime, db_session):
    enable(local_runtime)
    session_id = uuid4().hex
    seed(session_id)
    calls = []
    def handler(request, data):
        calls.append(data)
        if len(calls) == 1:
            return native({'field_ids': [], 'source_ids': [], 'need_older_history': False}, scale=0.0)
        session_store.set_summary_consent(session_id, False)
        return native(wire(reply='Câu trả lời từ ngữ cảnh đã cũ.'))
    install(monkeypatch, handler)
    with pytest.raises(asyncio.CancelledError):
        await advisor.answer('Cảm ơn bạn.', None, db_session, session_id)
    assert len(calls) == 2
    assert len(session_store.history(session_id)) == 2
