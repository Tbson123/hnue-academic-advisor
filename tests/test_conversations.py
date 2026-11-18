from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.orm import sessionmaker

from app.agents.session_store import AdvisorSessionStore
from app.core.database import Base
from app.models.entities import AppUser, ChatConversation, ChatMessage
from app.services.conversations import ConversationRepository, ConversationStorageError


@pytest.fixture
def repository(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'chat.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add_all([AppUser(id=i, username=f'owner-{i}', password_hash='synthetic') for i in (1, 2)])
    yield ConversationRepository(factory), factory
    engine.dispose()


def reply(request_id='test-request'):
    return dict(status='UNKNOWN', request_id=request_id, summary='Nội dung nguồn đã lưu', sections=[],
        actions=[], result_blocks=[], tool_calls=[dict(request_id=request_id, name='search_official_documents')],
        presentation_blocks=[dict(type='source_table', images=[dict(url='/api/knowledge/assets/'+'a'*64+'.png', pdf_page=2)])])


def test_restart_restores_complete_answer_images_and_inspector_without_draft(repository):
    repo, _ = repository
    first = AdvisorSessionStore(repo)
    first.create('chat', owner_user_id=1, schedule_key='user_1')
    first.replace_transcript('chat', [dict(course_code='TEST', credits=3, grade_point=0)])
    expected = reply()
    # Old saved answers retain their historical stamps; new answers no longer add them.
    expected["transcript_is_draft"] = True
    first.add_exchange('chat', 'Một câu hỏi', expected)
    restarted = AdvisorSessionStore(repo)
    assert restarted.authorize('chat', 1)
    restored = restarted.create('chat', owner_user_id=1)
    assert restored['history'][0]['content'] == 'Một câu hỏi'
    answer = restored['history'][1]['content']
    assert answer['presentation_blocks'] == expected['presentation_blocks']
    assert answer['status'] == 'UNKNOWN'
    assert answer['tool_calls'] == expected['tool_calls']
    assert answer['transcript_is_draft'] is True  # historical snapshot stamp, not a restored draft
    assert 'transcript' not in restored
    assert restarted.traces('chat', 'test-request') == expected['tool_calls']


def test_database_ownership_blocks_guessing_claiming_and_deleting_after_restart(repository):
    repo, _ = repository
    owner = AdvisorSessionStore(repo)
    owner.create('private', owner_user_id=1)
    owner.add_exchange('private', 'Câu hỏi riêng', reply())
    other = AdvisorSessionStore(repo)
    assert not other.authorize('private', 2, create=True)
    with pytest.raises(PermissionError):
        other.create('private', owner_user_id=2)
    assert other.list(owner_user_id=2) == []
    assert not other.delete('private')
    assert AdvisorSessionStore(repo).authorize('private', 1)


def test_pending_confirmation_and_credentials_are_never_persisted(repository):
    repo, factory = repository
    live = AdvisorSessionStore(repo)
    live.create('pending', owner_user_id=1)
    token = live.prepare_action('pending', 'restore_transcript_revision', {})
    original = reply()
    original.update(status='NEEDS_CONFIRMATION', actions=[dict(label='Thay đổi', confirmation_token=token)],
                    result_blocks=[dict(data=dict(confirmation_token=token, api_key='synthetic-secret'))])
    live.add_exchange('pending', 'Sửa dữ liệu', original)
    assert live.history('pending')[-1]['content']['actions'][0]['confirmation_token'] == token
    with factory() as db:
        saved = db.scalar(select(ChatMessage.payload).where(ChatMessage.role == 'assistant'))
        assert saved['actions'][0]['confirmation_token'] is None
        assert saved['result_blocks'][0]['data'] == dict(confirmation_token=None, api_key=None)
    restarted = AdvisorSessionStore(repo)
    assert restarted.authorize('pending', 1)
    assert restarted.consume_action('pending', token) is None
    assert any(s['title'] == 'Xác nhận đã hết hạn' for s in restarted.history('pending')[-1]['content']['sections'])
    assert original['actions'][0]['confirmation_token'] == token


def test_append_is_atomic_and_duplicate_request_does_not_duplicate_a_turn(repository):
    repo, factory = repository
    store = AdvisorSessionStore(repo)
    store.create('atomic', owner_user_id=1)
    store.add_exchange('atomic', 'Câu hỏi', reply())
    store.add_exchange('atomic', 'Câu hỏi', reply())
    assert len(store.history('atomic')) == 2
    with factory() as db:
        assert db.get(ChatConversation, 'atomic').message_count == 2
        assert [m.sequence for m in db.scalars(select(ChatMessage).order_by(ChatMessage.sequence))] == [1, 2]
    def fail_insert(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith('INSERT INTO chat_messages'):
            raise RuntimeError('synthetic insert failure')
    event.listen(factory.kw['bind'], 'before_cursor_execute', fail_insert)
    try:
        with pytest.raises(RuntimeError, match='synthetic insert failure'):
            store.add_exchange('atomic', 'Không được ghi một nửa', reply('failed'))
    finally:
        event.remove(factory.kw['bind'], 'before_cursor_execute', fail_insert)
    assert len(store.history('atomic')) == 2
    with factory() as db:
        assert db.get(ChatConversation, 'atomic').message_count == 2


def test_list_reads_metadata_and_soft_delete_cannot_be_resurrected(repository):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    for name in ('first', 'second'):
        store.create(name, owner_user_id=1)
        store.add_exchange(name, name, reply(name))
    restarted = AdvisorSessionStore(repo)
    rows = restarted.list(owner_user_id=1)
    assert [r['session_id'] for r in rows] == ['second', 'first']
    assert rows[0]['message_count'] == 2 and 'history' not in rows[0]
    assert restarted.authorize('first', 1)
    assert restarted.delete('first')
    assert not AdvisorSessionStore(repo).authorize('first', 1, create=True)
    assert [r['session_id'] for r in restarted.list(owner_user_id=1)] == ['second']


def test_new_chat_has_no_transcript_payload_and_legacy_switch_clears_context(repository):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    store.create('old', owner_user_id=1)
    store.replace_transcript('old', [dict(course_code='TEST')])
    store.add_exchange('old', 'Nội dung cũ', reply())
    cloned = store.create('new', copy_transcript_from='old', owner_user_id=1)
    assert 'transcript' not in cloned and cloned['history'] == []
    assert AdvisorSessionStore(repo).create('new', owner_user_id=1)['history'] == []
    store.select_student('old', 99)
    restored = AdvisorSessionStore(repo).create('old', owner_user_id=1)
    assert 'selected_student_id' not in restored and restored['history'] == []


def test_storage_failure_is_explicit_not_a_successful_ram_only_turn(repository, monkeypatch):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    store.create('failure', owner_user_id=1)
    def fail():
        from sqlalchemy.exc import OperationalError
        raise OperationalError('synthetic', {}, Exception('offline'))
    monkeypatch.setattr(repo, 'session_factory', fail)
    with pytest.raises(ConversationStorageError):
        store.add_exchange('failure', 'Không lưu được', reply())
    assert store.history('failure') == []


def test_pg_concurrent_append_jsonb_and_real_restart(pg_target):
    from sqlalchemy import inspect
    url, schema = pg_target
    engine = create_engine(url, hide_parameters=True)
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine.dispose()
    engine = create_engine(url.set(query={'options': f'-csearch_path={schema}'}), hide_parameters=True)
    with engine.connect() as connection:
        assert connection.scalar(text('SELECT current_schema()')) == schema
        assert connection.scalar(text("SELECT to_regclass('app_users')")) is None
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add(AppUser(id=1, username='synthetic-chat-owner', password_hash='synthetic'))
    repo = ConversationRepository(factory)
    repo.ensure('concurrent', 1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: repo.append_exchange('concurrent', 1, str(i), reply(str(i))), range(8)))
    restored = AdvisorSessionStore(repo)
    assert restored.authorize('concurrent', 1)
    assert len(restored.state('concurrent')['history']) == 16
    with factory() as db:
        assert [m.sequence for m in db.scalars(select(ChatMessage).order_by(ChatMessage.sequence))] == list(range(1, 17))
    assert str(next(c['type'] for c in inspect(engine).get_columns('chat_messages') if c['name'] == 'payload')) == 'JSONB'
    # A second Python process has no access to the original RAM store.
    import subprocess
    import sys
    probe = subprocess.run([sys.executable, '-c', """
import sys
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.agents.session_store import AdvisorSessionStore
from app.services.conversations import ConversationRepository
engine = create_engine(sys.stdin.read().strip(), hide_parameters=True)
store = AdvisorSessionStore(ConversationRepository(sessionmaker(engine, expire_on_commit=False)))
assert store.authorize('concurrent', 1)
assert len(store.state('concurrent')['history']) == 16
assert store.state('concurrent')['history'][1]['content']['presentation_blocks']
assert not store.authorize('concurrent', 2, create=True)
engine.dispose()
print('fresh-process restore OK')
"""], input=engine.url.render_as_string(hide_password=False), text=True, capture_output=True, timeout=20)
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == 'fresh-process restore OK'
    engine.dispose()


from tests.test_postgres_storage import pg_target  # explicit, isolated PostgreSQL schema fixture


def test_failed_creation_does_not_claim_ram_session(repository, monkeypatch):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    def collision(*args, **kwargs):
        raise PermissionError('Không tìm thấy cuộc trò chuyện')
    monkeypatch.setattr(repo, 'ensure', collision)
    assert not store.authorize('race', 2, create=True)
    assert not store.authorize('race', 2)
    assert store.list(owner_user_id=2) == []


@pytest.mark.asyncio
async def test_api_restart_images_owner_delete_and_database_failure(monkeypatch):
    from app.agents.session_store import session_store
    from tests.test_api import api_client, TestSessionLocal
    monkeypatch.setattr(session_store, '_sessions', {})
    monkeypatch.setattr(session_store, 'persistence', ConversationRepository(TestSessionLocal))
    async with api_client() as client:
        created = await client.post('/api/advisor/sessions', json={'session_id': 'persistent-api'})
        assert created.status_code == 200
        session_store.add_exchange('persistent-api', 'Xem mẫu đơn', reply())
        monkeypatch.setattr(session_store, '_sessions', {})  # fresh process state, same DB
        listed = (await client.get('/api/advisor/sessions')).json()
        assert listed[0]['session_id'] == 'persistent-api' and listed[0]['message_count'] == 2
        restored = await client.get('/api/advisor/sessions/persistent-api')
        assert restored.status_code == 200
        assert restored.json()['history'][1]['content']['presentation_blocks'] == reply()['presentation_blocks']
        original_auth = client.headers['Authorization']
        other = await client.post('/api/auth/register', json={'username': 'chat_other', 'full_name': 'Synthetic',
            'email': 'stu900005099@hnue.edu.vn', 'password': 'test-password-123'})
        assert other.status_code == 201
        client.headers['Authorization'] = f"Bearer {other.json()['token']}"
        monkeypatch.setattr(session_store, '_sessions', {})
        assert (await client.get('/api/advisor/sessions/persistent-api')).status_code == 404
        assert (await client.post('/api/advisor/sessions', json={'session_id': 'persistent-api'})).status_code == 404
        assert (await client.delete('/api/advisor/sessions/persistent-api')).status_code == 404
        assert (await client.get('/api/advisor/sessions')).json() == []
        client.headers['Authorization'] = original_auth
        assert (await client.delete('/api/advisor/sessions/persistent-api')).status_code == 200
        assert (await client.post('/api/advisor/sessions', json={'session_id': 'persistent-api'})).status_code == 404
        def offline(*args, **kwargs):
            raise ConversationStorageError('Chưa lưu được cuộc trò chuyện. Vui lòng thử lại.')
        monkeypatch.setattr(session_store.persistence, 'list_owned', offline)
        failed = await client.get('/api/advisor/sessions')
        assert failed.status_code == 503
        assert failed.json()['detail'] == 'Chưa lưu được cuộc trò chuyện. Vui lòng thử lại.'


def test_advisor_propagates_storage_failure_without_turning_it_into_ai_failure(repository, monkeypatch):
    from app.agents.session_store import session_store
    from tests.test_advisor_integration import run_advisor, valid_plan
    repo, _ = repository
    monkeypatch.setattr(session_store, '_sessions', {})
    monkeypatch.setattr(session_store, 'persistence', repo)
    session_store.create('advisor-offline', owner_user_id=1)
    calls = []
    def offline(*args):
        calls.append(1)
        raise ConversationStorageError('Chưa lưu được cuộc trò chuyện. Vui lòng thử lại.')
    monkeypatch.setattr(repo, 'append_exchange', offline)
    with pytest.raises(ConversationStorageError):
        run_advisor(monkeypatch, 'advisor-offline', 'Tôi có lịch học chưa?',
            [dict(status='NEEDS_INPUT', intent='schedule', summary='Chưa có lịch học.', sections=[])],
            plans=[valid_plan('get_class_schedule')])
    assert calls == [1]
    assert session_store.history('advisor-offline') == []
    assert not any(t['name'] == '__model_error__' for t in session_store.traces('advisor-offline'))


def test_rename_persists_survives_restart_and_blocks_auto_title_overwrite(repository):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    store.create('named', owner_user_id=1)
    # A title chosen before the first message must not be replaced by the automatic one.
    assert store.rename('named', '  Hỏi về   học phí  ')['title'] == 'Hỏi về học phí'
    store.add_exchange('named', 'Học phí kỳ này bao nhiêu?', reply('r1'))
    assert store.state('named')['title'] == 'Hỏi về học phí'
    restarted = AdvisorSessionStore(repo)
    assert restarted.authorize('named', 1)
    assert restarted.state('named')['title'] == 'Hỏi về học phí'
    assert restarted.list(owner_user_id=1)[0]['title'] == 'Hỏi về học phí'
    # Rewinding to an empty chat keeps the custom title too.
    repo.rewind('named', 1, 1, 'r1')
    assert repo.load('named', 1)['title'] == 'Hỏi về học phí'
    # Automatic title still works for chats never renamed.
    store.create('auto', owner_user_id=1)
    store.add_exchange('auto', 'Quy chế đào tạo nói gì về cảnh báo học tập?', reply('r2'))
    assert AdvisorSessionStore(repo).list(owner_user_id=1)[0]['title'].startswith('Quy chế đào tạo')
    with pytest.raises(ValueError):
        store.rename('named', '   ')
    with pytest.raises(ValueError):
        store.rename('named', 'x' * 121)
    with pytest.raises(PermissionError):
        repo.rename('named', 2, 'Của người khác')


def test_search_finds_titles_and_message_text_for_the_owner_only(repository):
    repo, _ = repository
    store = AdvisorSessionStore(repo)
    store.create('a', owner_user_id=1)
    store.add_exchange('a', 'Học phí kỳ này bao nhiêu?', dict(reply('r1'), summary='Theo nguồn: học phí 15 triệu một kỳ.',
        sections=[dict(title='Chi tiết', content='Mức thu theo tín chỉ 450.000 đồng.', items=[])]))
    store.create('b', owner_user_id=1)
    store.rename('b', 'Cảnh báo học tập')
    store.create('c', owner_user_id=2)
    store.add_exchange('c', 'Học phí của người khác', reply('r2'))
    # Title hit and message hits are separate; both scoped to the owner.
    hits = repo.search_owned(1, 'học phí')
    assert [h['session_id'] for h in hits] == ['a']
    assert hits[0]['title_match'] is True and hits[0]['match_count'] == 2
    first = hits[0]['matches'][0]
    assert first['role'] == 'user' and first['sequence'] == 1 and 'Học phí' in first['snippet']['text']
    assert first['snippet']['ranges'] == [[0, 3], [4, 7]]  # one range per word, so the UI can highlight each
    answer_hit = hits[0]['matches'][1]
    assert answer_hit['role'] == 'assistant' and 'tín chỉ' in answer_hit['snippet']['text']
    # Multiple terms are all required; order of words does not matter; case-insensitive.
    assert [h['session_id'] for h in repo.search_owned(1, 'TÍN CHỈ 450.000')] == ['a']
    assert repo.search_owned(1, 'tín chỉ bao nhiêu') == []  # terms must be in the same message (question vs answer)
    assert [h['session_id'] for h in repo.search_owned(1, 'cảnh báo')] == ['b']
    assert repo.search_owned(2, 'cảnh báo') == []
    assert repo.search_owned(1, '%') == [] and repo.search_owned(1, '_') == []  # LIKE wildcards are literal
    assert repo.search_owned(1, '   ') == []
    store.delete('a')
    assert repo.search_owned(1, 'học phí') == []
