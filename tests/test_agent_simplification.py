from contextvars import copy_context
from uuid import uuid4

import pytest

from app.agents import advisor
from app.agents.session_store import AdvisorSessionStore, session_store
from tests.test_advisor_integration import FakeChatGemini, run_advisor, valid_final
from tests.test_document_synthesis import trace as document_trace


def test_session_reads_reuse_state_without_allocating_or_exposing_mutable_data(monkeypatch):
    store = AdvisorSessionStore()
    new_state = store._new_state
    allocations = []

    def allocate():
        state = new_state()
        allocations.append(state)
        return state

    monkeypatch.setattr(store, '_new_state', allocate)
    assert store.history('first') == []
    state = store._sessions['first']
    store.replace_transcript('first', [{'course_code': 'TEST101', 'grade_point': 0}])
    for _ in range(3):
        assert store.selected_student('first') is None
        assert store.schedule_key('first') == 'first'
        assert store.traces('first') == []
        public = store.state('first')
        assert 'transcript' not in public
        public['history'].append({'role': 'user', 'content': 'Không sửa cache'})
        assert store.history('first') == []
        assert store.transcript('first')[0][0]['grade_point'] == 0
    assert store._sessions['first'] is state
    assert allocations == [state]

    assert store.history('second') == []
    assert len(allocations) == 2
    assert store._sessions['second'] is not state


def test_confirmation_preserves_argument_copy_turn_cancellation_and_single_use():
    store = AdvisorSessionStore()
    store.create('chat', owner_user_id=1)
    arguments = {'changes': {'grade_point': 3}}
    with store.turn_context('chat'):
        old_context = copy_context()
        token = store.prepare_action('chat', 'restore_transcript_revision', arguments)
        arguments['changes']['grade_point'] = 4
        pending = store.consume_action('chat', token)
        assert pending['arguments']['changes']['grade_point'] == 3
        assert pending['selected_student_id'] is None and pending['transcript_version'] == 0
        assert store.consume_action('chat', token) is None
        cancelled_token = store.prepare_action('chat', 'restore_transcript_revision', {})
        store.cancel_turn('chat')
    with store.turn_context('chat'):
        assert store.consume_action('chat', cancelled_token) is None
        with pytest.raises(ValueError, match='Lượt trả lời đã dừng'):
            old_context.run(store.prepare_action, 'chat', 'restore_transcript_revision', {})
        current_token = store.prepare_action('chat', 'restore_transcript_revision', {})
    assert store.consume_action('chat', current_token) is not None
    assert not store.authorize('chat', 2)


@pytest.mark.parametrize(('case', 'finalizer_calls', 'expected_status'), [
    ('empty', 0, 'NEEDS_INPUT'),
    ('mixed_sources', 0, 'UNKNOWN'),
    ('usable', 1, 'OK'),
])
def test_answer_preserves_finalizer_boundary_execution_state_and_history(
        monkeypatch, case, finalizer_calls, expected_status):
    session_id = 'simplification-' + uuid4().hex
    steps = [{'id': 'schedule', 'tool': 'get_class_schedule', 'arguments': {}, 'depends_on': []}]
    if case == 'mixed_sources':
        steps.append({'id': 'source', 'tool': 'search_official_documents',
                      'arguments': {'query': 'hồ sơ hỗ trợ'}, 'depends_on': []})

    def invoke(**kwargs):
        if kwargs['name'] == 'search_official_documents':
            trace = document_trace()
        else:
            output = ({'status': 'NEEDS_INPUT', 'data': None, 'missing_data': ['Cần lịch học đã lưu']}
                      if case == 'empty' else {'status': 'OK', 'data': {'classes': []}})
            trace = {'name': kwargs['name'], 'output': output}
        trace.update(call_id=kwargs['call_id'], request_id=kwargs['request_id'],
                     arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'], trace)
        return trace['output'], trace

    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    final = valid_final('Đã đọc lịch học')
    final['evidence_tool_call_ids'] = ['schedule']
    try:
        response = run_advisor(monkeypatch, session_id, 'Kiểm tra kết quả giúp tôi', [final],
                               plans=[{'intent': 'PERSONAL_CALCULATION', 'steps': steps}])
        assert response.status == expected_status
        assert len(FakeChatGemini.final_prompts) == finalizer_calls
        assert [step['id'] for step in response.execution_plan] == [step['id'] for step in steps]
        assert response.execution_rounds == [[step['id'] for step in steps]]
        assert set(response.working_memory) == {step['id'] for step in steps}
        assert response.verification['can_finalize'] is (case != 'empty')
        assert {block.tool_call_id for block in response.result_blocks} == {step['id'] for step in steps}
        history = session_store.history(session_id)
        assert len(history) == 2 and history[0]['content'] == 'Kiểm tra kết quả giúp tôi'
        saved = history[1]['content']
        assert saved['request_id'] == response.request_id
        assert saved['summary'] == response.summary
        assert saved['execution_plan'] == response.execution_plan
        assert saved['verification'] == response.verification
        assert saved['tool_calls'] == response.model_dump(mode='json')['tool_calls']
    finally:
        session_store.delete(session_id)
