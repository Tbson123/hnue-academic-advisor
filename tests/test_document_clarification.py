import json

import pytest
from pydantic import ValidationError

from app.agents import advisor
from app.agents.session_store import session_store
from app.services.document_synthesis import DocumentAnswer, DocumentReview, render_answer
from tests.test_document_rag_graph import answer, run, sources
from tests.test_document_repair import point, synthesis_app


QUESTION = 'Bạn đang học chương trình và khóa nào?'


@pytest.mark.asyncio
async def test_missing_user_scope_stops_without_retrieval_and_keeps_known_facts():
    old = sources()
    draft = answer(old).model_copy(update={'clarifications': [QUESTION]})
    # Validate through the actual model, not an unchecked model_copy attribute.
    draft = DocumentAnswer.model_validate(draft.model_dump())
    async def compose(_): return draft
    async def retrieve(): pytest.fail('Missing user input is not missing context')
    result = await run(old, compose, retrieve)
    assert result['decision'] == 'NEEDS_INPUT' and result['retries'] == 0
    sections = render_answer(result['draft'], result['sources'])
    assert any(QUESTION in s.items for s in sections)
    assert any('The source has a condition.' in s.content for s in sections)


@pytest.mark.asyncio
async def test_questions_cannot_bypass_invalid_source_bindings():
    draft = DocumentAnswer(points=[dict(question='Condition', content='The source has a condition.',
        source_id='S999', paragraph_ids=['P1'])], clarifications=[QUESTION])
    async def compose(_): return draft
    async def retrieve(): return sources('new')
    result = await run(sources(), compose, retrieve)
    assert result['retries'] == 1 and result['decision'] == 'RETRY_LIMIT'


def test_question_urls_and_truthy_review_flags_are_rejected():
    with pytest.raises(ValueError, match='MODEL_URL'):
        render_answer(DocumentAnswer(clarifications=['Mở https://untrusted.example nhé?']), sources())
    with pytest.raises(ValidationError):
        DocumentReview(checks=[], clarification_checks=['true'])


@pytest.mark.asyncio
async def test_advisor_asks_verified_question_without_inventing_missing_documents(synthesis_app):
    execute, calls, _ = synthesis_app
    response = await execute({'clarifications': [QUESTION]},
        review={'checks': [], 'clarification_checks': [True]}, message='Quy định nào áp dụng cho em?')
    assert response.status == 'NEEDS_INPUT' and QUESTION in response.missing_inputs
    assert any(QUESTION in s.items for s in response.sections)
    assert not any(s.title == 'Phần chưa đủ căn cứ' for s in response.sections)
    assert len(calls) == 2  # One compose and one review, no repair/recompose.
    graph = next(t['output'] for t in response.tool_calls if t['name'] == '__document_rag_graph__')
    assert graph['status'] == 'NEEDS_INPUT' and graph['retries'] == 0


@pytest.mark.asyncio
async def test_unnecessary_question_is_filtered_by_review(synthesis_app):
    execute, _, _ = synthesis_app
    response = await execute({'points': [point()], 'clarifications': [QUESTION]},
        review={'checks': [dict(point_index=0, supported=True, reason='Khớp đoạn nguồn.')],
                'clarification_checks': [False]})
    assert response.status != 'NEEDS_INPUT'
    assert QUESTION not in str(response.model_dump())
    assert any('15 ngày' in s.content for s in response.sections)


@pytest.mark.asyncio
async def test_unreviewed_question_does_not_reach_user(synthesis_app):
    execute, _, _ = synthesis_app
    response = await execute({'clarifications': [QUESTION]}, review={'checks': []})
    assert response.status != 'NEEDS_INPUT'
    assert QUESTION not in str(response.model_dump())


@pytest.mark.asyncio
async def test_source_scope_can_use_bounded_history_without_raw_evidence(synthesis_app, monkeypatch):
    execute, calls, _ = synthesis_app
    history = [dict(role='user', content='Mình học chương trình A, khóa đã nêu.'),
        dict(role='assistant', content=dict(status='NEEDS_INPUT', summary='',
            sections=[dict(title='Cần bạn bổ sung', content='RAW_SOURCE_NOT_CONTEXT', items=[])],
            tool_calls=[dict(private='RAW_TRACE_NOT_CONTEXT')]))]
    response = await execute({'points': [point()]}, message='Vậy thời hạn là bao lâu?', history=history)
    assert any('15 ngày' in s.content for s in response.sections)
    for messages in calls:
        payload = json.loads(messages[-1].content)
        assert payload['conversation_context'][0]['content'] == history[0]['content']
        assert 'RAW_SOURCE_NOT_CONTEXT' not in json.dumps(payload['conversation_context'])
        assert 'RAW_TRACE_NOT_CONTEXT' not in json.dumps(payload['conversation_context'])
