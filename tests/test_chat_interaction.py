import asyncio
from contextvars import copy_context
from uuid import uuid4

import pytest
from pydantic import ValidationError


@pytest.mark.parametrize('wire_object', [False, True])
@pytest.mark.parametrize('message', ['ê', 'cảm ơn nha', 'ý mình là bạn nói ngắn hơn được không?', 'Mình đang hơi lo, nói chuyện chút nhé'])
def test_dialogue_is_answered_by_model_without_business_tools(monkeypatch, message, wire_object):
    from app.agents.session_store import session_store
    from tests.test_advisor_integration import run_advisor, FakeChatGemini
    session_id = uuid4().hex
    from app.agents.planner_runtime import ExecutionPlanProposal
    proposal = dict(intent='CONVERSATION', reply='Mình đây, bạn cứ nói nhé.', steps=[])
    response = run_advisor(monkeypatch, session_id, message, [], plans=[ExecutionPlanProposal(**proposal) if wire_object else proposal])
    assert response.status == 'OK' and response.intent == 'conversation'
    assert response.summary == 'Mình đây, bạn cứ nói nhé.'
    assert response.execution_plan == [] and response.result_blocks == []
    assert not any(not t['name'].startswith('__') for t in response.tool_calls)
    assert FakeChatGemini.final_prompts == []
    assert session_store.history(session_id)[-1]['content']['summary'] == response.summary


def test_conversation_proposal_cannot_mix_tools_and_free_reply():
    from app.agents.planner_runtime import ExecutionPlanProposal
    with pytest.raises(ValidationError):
        ExecutionPlanProposal(intent='CONVERSATION', reply=' ', steps=[])
    with pytest.raises(ValidationError):
        ExecutionPlanProposal(intent='CONVERSATION', reply='Xin chào', steps=[dict(id='a', tool='get_academic_status', arguments_json='{}')])
    with pytest.raises(ValidationError):
        ExecutionPlanProposal(intent='SOURCE_CONTENT', steps=[])


@pytest.mark.asyncio
async def test_parallel_chats_cancel_one_and_reject_overlapping_same_chat():
    from app.services.chat_runs import ChatRunRegistry, ChatBusyError
    registry = ChatRunRegistry()
    entered_a, entered_b, release_b = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def a(cancelled):
        assert not cancelled
        entered_a.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0)  # repeated stop must not cancel persistence/cleanup
            return 'cancelled-a'
    async def b(cancelled):
        entered_b.set()
        await release_b.wait()
        return 'finished-b'
    task_a = asyncio.create_task(registry.run('a', 1, 'turn-a', a))
    task_b = asyncio.create_task(registry.run('b', 1, 'turn-b', b))
    await asyncio.wait_for(asyncio.gather(entered_a.wait(), entered_b.wait()), 1)
    with pytest.raises(ChatBusyError):
        await registry.run('a', 1, 'duplicate', a)
    with pytest.raises(PermissionError):
        await registry.cancel('a', 2, 'turn-a')
    assert await asyncio.gather(registry.cancel('a', 1, 'turn-a'), registry.cancel('a', 1, 'turn-a')) == [True, True]
    assert await task_a == 'cancelled-a'
    assert not task_b.done() and 'b' in registry.active
    release_b.set()
    assert await task_b == 'finished-b'
    assert not registry.active


@pytest.mark.asyncio
async def test_early_and_stale_stop_ids_and_http_disconnect():
    from app.services.chat_runs import ChatRunRegistry
    registry = ChatRunRegistry()
    assert not await registry.cancel('chat', 1, 'early')
    async def early(cancelled):
        assert cancelled
        return 'stopped before model'
    assert await registry.run('chat', 1, 'early', early) == 'stopped before model'
    entered, release, persisted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def work(cancelled):
        assert not cancelled
        entered.set()
        await release.wait()
        persisted.set()
        return 'saved'
    request = asyncio.create_task(registry.run('chat', 1, 'new', work))
    await entered.wait()
    assert not await registry.cancel('chat', 1, 'old')
    request.cancel()  # network disconnect, not the explicit stop action
    with pytest.raises(asyncio.CancelledError):
        await request
    assert 'chat' in registry.active
    release.set()
    await asyncio.wait_for(persisted.wait(), 1)
    await asyncio.sleep(0)
    assert not registry.active


def test_cancel_blocks_late_thread_traces_and_confirmation():
    from app.agents.session_store import AdvisorSessionStore
    store = AdvisorSessionStore()
    store.create('thread')
    with store.turn_context('thread'):
        old_context = copy_context()
        token = store.prepare_action('thread', 'restore_transcript_revision', {})
        store.cancel_turn('thread')
    with store.turn_context('thread'):
        old_context.run(store.add_trace, 'thread', dict(request_id='old', name='old-worker'))
        with pytest.raises(ValueError):
            old_context.run(store.prepare_action, 'thread', 'restore_transcript_revision', {})
        assert store.consume_action('thread', token) is None
        store.add_trace('thread', dict(request_id='new', name='new-worker'))
    assert [t['name'] for t in store.traces('thread')] == ['new-worker']


def test_rewind_removes_answer_and_suffix_and_invalidates_actions(repository):
    from app.agents.session_store import AdvisorSessionStore
    from app.services.conversations import ConversationConflictError
    from tests.test_conversations import reply
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    store.create('edited', owner_user_id=1)
    for i in range(3):
        store.add_exchange('edited', f'question-{i}', reply(f'request-{i}'))
    token = store.prepare_action('edited', 'restore_transcript_revision', {})
    with pytest.raises(ConversationConflictError):
        store.rewind('edited', 3, 'stale-cursor')
    assert len(repo.load('edited', 1)['history']) == 6
    with pytest.raises(PermissionError):
        repo.rewind('edited', 2, 3, 'request-2')
    store.rewind('edited', 3, 'request-2')
    assert len(store.history('edited')) == len(repo.load('edited', 1)['history']) == 2
    assert store.consume_action('edited', token) is None
    store.add_exchange('edited', 'edited-question', reply('new-request'))
    restarted = AdvisorSessionStore(repo)
    assert restarted.authorize('edited', 1)
    assert [m['content'] for m in restarted.history('edited') if m['role'] == 'user'] == ['question-0', 'edited-question']
    assert not restarted.traces('edited', 'request-2')


@pytest.mark.asyncio
async def test_api_parallel_cancel_edit_conflict_and_restart(monkeypatch):
    from app.agents import advisor
    from app.agents.session_store import session_store
    from app.api import routes
    from app.schemas import AdvisorResponse
    from app.services.chat_runs import ChatRunRegistry
    from app.services.conversations import ConversationRepository
    from tests.test_api import api_client, TestSessionLocal
    monkeypatch.setattr(session_store, '_sessions', {})
    monkeypatch.setattr(session_store, 'persistence', ConversationRepository(TestSessionLocal))
    monkeypatch.setattr(routes, 'chat_runs', ChatRunRegistry())
    gates = {name: asyncio.Event() for name in ('a', 'b')}
    entered = {name: asyncio.Event() for name in ('a', 'b')}
    async def answer(message, student_id, db, session_id):
        if message == 'wait':
            entered[session_id].set()
            await gates[session_id].wait()
        response = AdvisorResponse(status='OK', intent='conversation', summary=f'reply: {message}',
            request_id=uuid4().hex, session_id=session_id)
        session_store.add_exchange(session_id, message, response.model_dump(mode='json'))
        return response
    monkeypatch.setattr(advisor, 'answer', answer)
    async with api_client() as client:
        for session_id in gates:
            assert (await client.post('/api/advisor/sessions', json=dict(session_id=session_id))).status_code == 200
        def ask(session_id, message='wait', **extra):
            return client.post('/api/advisor/chat', json=dict(session_id=session_id, message=message, turn_id=f'turn-{session_id}', **extra))
        a, b = asyncio.create_task(ask('a')), asyncio.create_task(ask('b'))
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in entered.values())), 1)
        assert (await ask('a')).status_code == 409
        assert (await client.delete('/api/advisor/sessions/a')).status_code == 409
        stopped = await client.post('/api/advisor/sessions/a/cancel', json=dict(turn_id='turn-a'))
        assert stopped.status_code == 200
        assert (await a).json()['status'] == 'CANCELLED'
        assert not b.done()
        gates['b'].set()
        assert (await b).json()['summary'] == 'reply: wait'
        first = (await ask('a', 'one')).json()
        last = (await ask('a', 'two')).json()
        assert (await ask('a', 'edited', edit_from_sequence=3, expected_last_request_id=first['request_id'])).status_code == 409
        edited = await ask('a', 'edited', edit_from_sequence=3, expected_last_request_id=last['request_id'])
        assert edited.status_code == 200 and edited.json()['summary'] == 'reply: edited'
        assert (await ask('a', 'invalid', edit_from_sequence=3)).status_code == 422
        monkeypatch.setattr(session_store, '_sessions', {})
        history = (await client.get('/api/advisor/sessions/a')).json()['history']
        assert len(history) == 4
        assert [m['content'] for m in history if m['role']=='user'] == ['wait', 'edited']
        assert history[1]['content']['status'] == 'CANCELLED'
        assert (await client.post('/api/advisor/sessions/a/cancel', json=dict(turn_id='old'))).status_code == 200


from tests.test_conversations import repository


def test_postgres_rewind_is_atomic_and_keeps_sequence(pg_target):
    from sqlalchemy import create_engine, select, text
    from sqlalchemy.orm import sessionmaker
    from app.core.database import Base
    from app.models.entities import AppUser, ChatMessage
    from app.services.conversations import ConversationRepository, ConversationConflictError
    from tests.test_conversations import reply
    url,schema=pg_target
    engine=create_engine(url,hide_parameters=True)
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine.dispose()
    engine=create_engine(url.set(query={'options':f'-csearch_path={schema}'}),hide_parameters=True)
    Base.metadata.create_all(engine)
    factory=sessionmaker(engine,expire_on_commit=False)
    with factory.begin() as db:
        db.add(AppUser(id=1,username='synthetic-rewind',password_hash='synthetic'))
    repo=ConversationRepository(factory)
    repo.ensure('pg-edit',1)
    for i in range(3): repo.append_exchange('pg-edit',1,f'q{i}',reply(f'r{i}'))
    with pytest.raises(ConversationConflictError): repo.rewind('pg-edit',1,3,'r0')
    assert len(repo.load('pg-edit',1)['history'])==6
    repo.rewind('pg-edit',1,3,'r2')
    repo.append_exchange('pg-edit',1,'edited',reply('new'))
    with factory() as db:
        rows=db.scalars(select(ChatMessage).order_by(ChatMessage.sequence)).all()
        assert [r.sequence for r in rows]==[1,2,3,4]
        assert [r.content_text for r in rows if r.role=='user']==['q0','edited']
    engine.dispose()

from tests.test_postgres_storage import pg_target


def test_router_failure_does_not_guess_an_academic_tool_for_dialogue(monkeypatch):
    from tests.test_advisor_integration import run_advisor
    response=run_advisor(monkeypatch,uuid4().hex,'ê',[],plans=[RuntimeError('503 service unavailable')])
    assert response.status=='AI_UNAVAILABLE'
    assert not response.execution_plan and not response.result_blocks
    assert not any(not t['name'].startswith('__') for t in response.tool_calls)
