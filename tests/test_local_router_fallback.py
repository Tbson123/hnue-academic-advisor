"""All transports/models in this file are synthetic. Never use live inference."""
import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from app.services import local_router
from tests.test_conversation_routing import FakeModel, ServiceError
from tests.test_dialogue_routing_integration import forbid_heavy_work
from tests.test_local_router import response, task, transport, wire
from tests.test_local_router_runtime import install_transport, local_runtime
from tests.test_rag_chat import db_session


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / 'synthetic-token'
    path.write_text(secrets.token_hex(16))
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize('valid_on', [1, 2, 3])
async def test_exact_retries_original_payload_and_seeds(monkeypatch, token_file, valid_on):
    calls = []
    original_question = 'Tìm thủ tục này, giữ nguyên câu hỏi nhé?'
    def handler(request):
        assert request.headers['authorization'] == 'Bearer ' + token_file.read_text()
        calls.append(json.loads(request.content))
        return response(wire(reply='Chào bạn') if len(calls) == valid_on else 'broken JSON')
    transport(monkeypatch, handler)
    result, metrics = await local_router.route_local_conversation(
        'http://router.invalid', 'm', original_question, [], 15, token_file)
    assert result.intent == 'CONVERSATION' and len(calls) == metrics['attempts'] == valid_on
    assert [(c['temperature'], c['seed']) for c in calls] == [(0, 22), (.3, 23), (.3, 24)][:valid_on]
    assert all(c['messages'] == calls[0]['messages'] for c in calls)
    assert json.loads(calls[0]['messages'][1]['content'])['message'] == original_question
    assert all(c['response_format'] == calls[0]['response_format'] for c in calls)
    assert metrics['attempt_results'][-1]['reason'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('prior_plan_failure', [False, True])
@pytest.mark.parametrize('failure', ['timeout', 'disconnect', 'http401', 'http429', 'http503', 'redirect'])
async def test_transient_connection_retries_are_bounded_and_auth_errors_stop(monkeypatch, token_file, failure, prior_plan_failure):
    calls = []
    async def handler(request):
        calls.append(request)
        if prior_plan_failure and len(calls) == 1:
            return response('broken')
        if failure == 'timeout':
            await asyncio.Event().wait()
        if failure == 'disconnect':
            raise httpx.ConnectError('Do not persist headers: ' + request.headers['authorization'])
        code = 302 if failure == 'redirect' else int(failure[4:])
        return httpx.Response(code, headers={'location': 'http://untrusted.invalid'}, text=request.headers['authorization'])
    transport(monkeypatch, handler)
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await local_router.route_local_conversation('http://router.invalid', 'm', 'original', [], .01, token_file)
    assert error.value.kind == 'CONNECTION'
    expected = 3 if failure in {'timeout','disconnect','http429','http503'} else 1 + prior_plan_failure
    assert len(calls) == len(error.value.attempts) == expected
    assert error.value.failed_plans == []  # connection fallback receives no earlier errors either
    assert token_file.read_text() not in str(error.value) + json.dumps(error.value.metrics)


@pytest.mark.asyncio
@pytest.mark.parametrize('token_mode', ['missing', 'absent', 'empty', 'newline', 'nonascii'])
async def test_bad_key_never_makes_unauthenticated_request(monkeypatch, token_file, token_mode):
    if token_mode == 'absent':
        token_file.unlink()
    elif token_mode in {'empty', 'newline', 'nonascii'}:
        token_file.write_text({'empty': '', 'newline': 'a\nb', 'nonascii': 'á'}[token_mode])
    calls = []
    transport(monkeypatch, lambda request: calls.append(request))
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await local_router.route_local_conversation('http://router.invalid', 'm', 'q', [], 1,
            None if token_mode == 'missing' else token_file)
    assert not calls and error.value.kind == 'CONFIGURATION' and not error.value.attempts


@pytest.mark.asyncio
async def test_legacy_timeout_is_capped_at_15_per_attempt(monkeypatch, token_file):
    limits = []
    @asynccontextmanager
    async def timeout(seconds):
        limits.append(seconds)
        yield
    monkeypatch.setattr(local_router.asyncio, 'timeout', timeout)
    transport(monkeypatch, lambda request: response('broken'))
    with pytest.raises(local_router.LocalRouterFailure):
        await local_router.route_local_conversation('http://router.invalid', 'm', 'q', [], 120, token_file)
    assert limits == [15, 15, 15]


@pytest.mark.asyncio
@pytest.mark.parametrize('attempt_number', [1, 2, 3])
async def test_cancel_never_retries_or_switches_provider(monkeypatch, token_file, attempt_number):
    entered, stopped = asyncio.Event(), asyncio.Event()
    calls = []
    async def handler(request):
        calls.append(request)
        if len(calls) < attempt_number:
            return response('broken')
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
    transport(monkeypatch, handler)
    pending = asyncio.create_task(local_router.route_local_conversation(
        'http://router.invalid', 'm', 'q', [], 1, token_file))
    await entered.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(calls) == attempt_number and stopped.is_set()


def cloud(monkeypatch, config, *results):
    import langchain_google_genai
    config.google_api_key = 'synthetic-api-key'
    config.gemini_model = 'synthetic-business-model'
    config.gemini_routing_model = 'synthetic-routing-model'
    model = FakeModel(*results)
    model.constructions = []
    def construct(**kwargs):
        model.constructions.append(kwargs)
        return model
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', construct)
    return model


async def answer(message='Câu hỏi gốc', session_id=None):
    with db_session() as db:
        return await advisor.answer(message, None, db, session_id or uuid4().hex)


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['plan', 'connection', 'plan_then_connection'])
async def test_fallback_receives_only_allowed_reference_data_and_traces(monkeypatch, local_runtime, failure, caplog):
    model = cloud(monkeypatch, local_runtime, {'intent': 'CONVERSATION', 'reply': 'Bạn hỏi khóa nào?'})
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        if failure == 'connection' or (failure == 'plan_then_connection' and len(calls) >= 2):
            raise httpx.ConnectError(request.headers['authorization'])
        return response({'bad_plan': 'FAILED_PLAN_SENTINEL', 'url': 'https://invented.invalid/x'})
    install_transport(monkeypatch, handler)
    forbid_heavy_work(monkeypatch)
    session_id = uuid4().hex
    session_store.create(session_id)
    session_store.add_exchange(session_id, 'Lịch sử thật', {'summary': 'Nguồn cũ',
        'citations': [{'source_url': 'https://example.org/history'}]})
    actual = await answer(session_id=session_id)
    assert actual.status == 'OK' and actual.summary == 'Bạn hỏi khóa nào?'
    assert len(calls) == 3
    assert len(model.calls) == len(model.constructions) == 1
    assert model.constructions[0]['model'] == local_runtime.gemini_routing_model
    assert model.constructions[0]['max_retries'] == 0
    payload = json.loads(model.calls[0][-1].content)
    assert payload['message'] == 'Câu hỏi gốc' and payload['history'][0]['content'] == 'Lịch sử thật'
    if failure == 'plan':
        assert len(payload['failed_router_plans']) == 3
        assert all(p['reason'] == 'PLAN_REJECTED' for p in payload['failed_router_plans'])
        assert 'DỮ LIỆU THAM KHẢO' in model.calls[0][0].content
    else:
        assert set(payload) == {'message', 'history'}
        assert 'FAILED_PLAN_SENTINEL' not in str(model.calls)
    local, fallback = actual.tool_calls
    assert local['arguments']['provider'] == 'local'
    assert local['output']['attempts'] == len(calls)
    assert local['output']['failure_kind'] == ('PLAN' if failure == 'plan' else 'CONNECTION')
    assert fallback['arguments']['provider'] == 'gemini' and fallback['arguments']['fallback_from'] == 'local'
    assert actual.actions == actual.execution_plan == actual.citations == []
    persisted = json.dumps(session_store.history(session_id), ensure_ascii=False)
    assert 'FAILED_PLAN_SENTINEL' not in persisted and 'invented.invalid' not in persisted
    assert local_runtime.local_router_token_file.read_text() not in persisted + caplog.text + str(model.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['source_urls', 'query', 'reply', 'catalog'])
async def test_failed_plan_url_cannot_be_laundered_through_gemini(monkeypatch, local_runtime, field):
    url = 'https://invented.invalid/x'
    route = {'intent': 'BUSINESS', 'source_urls': [url]}
    if field == 'query':
        route = {'intent': 'BUSINESS', 'search_requests': [{'query': 'đọc ' + url, 'search_intent': 'CONTENT'}]}
    elif field == 'reply':
        route = {'intent': 'CONVERSATION', 'reply': 'Xem ' + url}
    elif field == 'catalog':
        route = {'intent': 'BUSINESS', 'catalog_request': {'query': url}}
    model = cloud(monkeypatch, local_runtime, route)
    install_transport(monkeypatch, lambda request: response({'url': url}))
    forbid_heavy_work(monkeypatch)
    actual = await answer()
    assert actual.status == 'AI_UNAVAILABLE' and len(model.calls) == 1
    assert actual.actions == actual.execution_plan == actual.citations == []
    assert len(actual.tool_calls) == 2 and actual.tool_calls[-1]['output']['status'] == 'FAILED'


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['invalid', 'timeout', '503', 'quota', 'auth'])
async def test_gemini_failure_is_terminal_and_never_calls_tools(monkeypatch, local_runtime, failure):
    bad = {'intent': 'BUSINESS', 'reply': 'not allowed'}
    if failure in {'503', 'quota', 'auth'}:
        bad = ServiceError({'503': 503, 'quota': 429, 'auth': 403}[failure])
    model = cloud(monkeypatch, local_runtime, bad)
    stopped = asyncio.Event()
    if failure == 'timeout':
        async def blocked(messages):
            model.calls.append(messages)
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        model.ainvoke = blocked
        local_runtime.local_router_fallback_timeout_seconds = .01
    install_transport(monkeypatch, lambda request: httpx.Response(503))
    forbid_heavy_work(monkeypatch)
    actual = await answer()
    assert actual.status == 'AI_UNAVAILABLE' and actual.intent == 'system_error'
    assert len(model.calls) == len(model.constructions) == 1
    assert actual.actions == actual.execution_plan == actual.citations == []
    if failure == 'timeout':
        assert stopped.is_set()


@pytest.mark.asyncio
async def test_local_clarification_stops_before_any_tool(monkeypatch, local_runtime):
    install_transport(monkeypatch, lambda request: response(wire([task('RECORDS', 'Sửa điểm', 'a')],
        [{'question': 'Bạn chọn lần học nào?', 'blocked_task_ids': ['a']}], reply='Mình cần hỏi thêm.')))
    forbid_heavy_work(monkeypatch)
    actual = await answer('Sửa điểm môn này')
    assert actual.status == 'OK' and actual.intent == 'conversation'
    assert 'Bạn chọn lần học nào?' in actual.summary and len(actual.tool_calls) == 1
    assert actual.tool_calls[0]['output']['attempts'] == 1


@pytest.mark.asyncio
async def test_cancel_during_gemini_fallback_does_not_call_tools(monkeypatch, local_runtime):
    model = cloud(monkeypatch, local_runtime)
    entered, stopped = asyncio.Event(), asyncio.Event()
    async def blocked(messages):
        model.calls.append(messages)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
    model.ainvoke = blocked
    install_transport(monkeypatch, lambda request: httpx.Response(503))
    forbid_heavy_work(monkeypatch)
    pending = asyncio.create_task(answer())
    await entered.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(model.calls) == 1 and stopped.is_set()


@pytest.mark.asyncio
async def test_unconfigured_gemini_stops_with_safe_traces(monkeypatch, local_runtime):
    install_transport(monkeypatch, lambda request: httpx.Response(503))
    forbid_heavy_work(monkeypatch)
    actual = await answer()
    assert actual.status == 'AI_UNAVAILABLE'
    assert [t['arguments']['provider'] for t in actual.tool_calls] == ['local', 'gemini']
    assert actual.tool_calls[0]['output']['attempts'] == 3


@pytest.mark.asyncio
async def test_response_echo_of_authentication_never_leaks(monkeypatch, local_runtime, caplog):
    secret = local_runtime.local_router_token_file.read_text()
    model = cloud(monkeypatch, local_runtime, {'intent': 'CONVERSATION', 'reply': 'Bạn hỏi gì?'})
    install_transport(monkeypatch, lambda request: response({'bad': request.headers['authorization']}))
    forbid_heavy_work(monkeypatch)
    actual = await answer()
    assert actual.status == 'OK' and secret not in json.dumps(actual.model_dump()) + caplog.text + str(model.calls)
    assert '[REDACTED]' in model.calls[0][-1].content


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['current', 'history'])
async def test_fallback_can_still_select_urls_from_real_messages(field):
    from app.services.conversation_routing import route_conversation
    url = 'https://example.org/real'
    model = FakeModel({'intent': 'BUSINESS', 'source_urls': [url],
                       'search_requests': [{'query': 'đọc ' + url, 'search_intent': 'CONTENT'}]})
    route, _ = await route_conversation(model, 'đọc ' + url if field == 'current' else 'đọc nguồn cũ',
        [{'role': 'assistant', 'content': {'summary': 'Nguồn thật', 'citations': [{'source_url': url}]}}]
        if field == 'history' else [], 1, fallback=True,
        failed_plans=[{'output': 'https://invented.invalid/x', 'reason': 'PLAN_REJECTED'}])
    assert route.source_urls == [url]


@pytest.mark.asyncio
@pytest.mark.parametrize('body,reason', [
    ('not a JSON envelope', 'INVALID_RESPONSE'),
    ({'choices': []}, 'INVALID_RESPONSE'),
    ({'choices': [{'finish_reason': 'stop', 'message': {'content': 'bad JSON'}}]}, 'INVALID_JSON'),
])
async def test_malformed_envelopes_are_plan_failures_with_reference_output(monkeypatch, token_file, body, reason):
    transport(monkeypatch, lambda request: httpx.Response(200, text=body) if isinstance(body, str)
              else httpx.Response(200, json=body))
    with pytest.raises(local_router.LocalRouterFailure) as error:
        await local_router.route_local_conversation('http://router.invalid', 'm', 'q', [], 1, token_file)
    assert error.value.kind == 'PLAN' and len(error.value.failed_plans) == 3
    assert all(p['reason'] == reason and p['output'] and p['detail'] for p in error.value.failed_plans)


@pytest.mark.asyncio
@pytest.mark.parametrize('tasks', [
    [task(task_id='a'), task(task_id='b', depends_on_task_ids=['a'])],
    [task('CATALOG', 'Danh mục mẫu', 'a', catalog_request={'group': 'FORMS', 'query': '', 'page': 1, 'page_size': 10}),
     task('CATALOG', 'Danh mục quy chế', 'b', catalog_request={'group': 'REGULATIONS', 'query': '', 'page': 1, 'page_size': 10})],
    [task(task_id='a', selected_source_indexes=[1], scope='WHOLE_DOCUMENT'), task(task_id='b')],
    [task(task_id='a', selected_source_indexes=[1]), task(task_id='b')],
    [task(selected_source_indexes=[1, 2, 3, 4, 5])],
])
async def test_lossy_adapter_mapping_is_rejected_and_passes_reason_to_fallback(monkeypatch, local_runtime, tasks):
    model = cloud(monkeypatch, local_runtime, {'intent': 'CONVERSATION', 'reply': 'Bạn muốn ưu tiên phần nào?'})
    install_transport(monkeypatch, lambda request: response(wire(tasks)))
    forbid_heavy_work(monkeypatch)
    actual = await answer('Xem các nguồn ' + ' '.join(f'https://example.org/{i}' for i in range(5)))
    assert actual.status == 'OK'
    failed = json.loads(model.calls[0][-1].content)['failed_router_plans']
    assert len(failed) == 3 and all(p['reason'] == 'ROUTE_REJECTED' for p in failed)
    assert all('DialogueRoute' in p['detail']['message'] for p in failed)
    assert actual.tool_calls[0]['output']['attempts'] == 3
