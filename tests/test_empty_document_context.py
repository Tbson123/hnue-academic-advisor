import asyncio
from uuid import uuid4

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from app.services.document_synthesis import DocumentAnswer, render_answer
from tests.test_rag_chat import db_session, settings


@pytest.mark.parametrize('mode,message,urls', [
    ('SEARCH', 'Cho mình thông tin thủ tục trong kho tài liệu.', []),
    ('SEARCH', 'Thông tin tại https://example.org/one là gì?', []),
    ('OVERVIEW', 'Đọc https://example.org/two giúp mình.', ['https://example.org/two']),
    ('OVERVIEW', 'Cho mình nội dung https://other.example/three và https://example.org/four.',
     ['https://other.example/three', 'https://example.org/four']),
])
def test_empty_context_is_unknown_without_synthesis_rejection(monkeypatch, tmp_path, mode, message, urls):
    import langchain_google_genai

    calls = []

    class Fake:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, **kwargs):
            class Invoker:
                async def ainvoke(self, messages):
                    calls.append(schema.__name__)
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS', 'source_mode': mode, 'source_urls': urls}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'steps': [{'id': 'doc', 'tool': 'search_official_documents',
                            'arguments': {'query': 'public source request', 'search_intent': 'CONTENT',
                                          'source_mode': mode, 'source_urls': urls}, 'depends_on': []}]}
                    raise AssertionError('Empty evidence must not invoke a paid composer or reviewer')
            return Invoker()

    def execute(**kwargs):
        assert kwargs['arguments']['source_mode'] == mode
        assert kwargs['arguments']['source_urls'] == urls
        evidence = {'call_id': kwargs['call_id'], 'name': kwargs['name'],
            'arguments': kwargs['arguments'], 'request_id': kwargs['request_id'],
            'output': {'status': 'UNKNOWN', 'data': None, 'reference_links': [],
                       'missing_data': ['Không có nội dung phù hợp trong kho.']}}
        session_store.add_trace(kwargs['session_id'], evidence)
        return evidence['output'], evidence

    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path / 'empty.sqlite3'))
    monkeypatch.setattr(advisor, 'execute_tool', execute)
    sid = 'empty-source-' + uuid4().hex
    try:
        with db_session() as db:
            result = asyncio.run(advisor.answer(message, None, db, sid))
        assert result.status == 'UNKNOWN'
        assert not result.citations and not result.presentation_blocks
        assert result.missing_inputs == ['Không có nội dung phù hợp trong kho.']
        assert 'ở bên dưới' not in result.summary
        assert any(section.title == 'Phần chưa đủ căn cứ' for section in result.sections)
        synthesis = next(t['output'] for t in result.tool_calls if t['name'] == '__document_synthesis__')
        assert synthesis['status'] != 'REJECTED'
        assert calls == ['DialogueRoute', 'ExecutionPlanProposal']
        graph = next(t['output'] for t in result.tool_calls if t['name'] == '__document_rag_graph__')
        assert graph['status'] == ('NO_NEW_CONTEXT' if mode == 'SEARCH' else 'RETRY_DISABLED')
        assert graph['retries'] == (1 if mode == 'SEARCH' else 0)
    finally:
        session_store.delete(sid)


def test_model_url_guard_remains_enabled_for_unanswered_items():
    with pytest.raises(ValueError, match='MODEL_URL'):
        render_answer(DocumentAnswer(unanswered=['See https://example.org/invented']), [])


def test_search_service_outage_is_reported_as_a_system_error_not_missing_evidence(monkeypatch, tmp_path):
    """18/11/2026: with the search service down the answer said the documents lacked evidence and spent a turn."""
    import langchain_google_genai

    outage = 'Dịch vụ tìm kiếm tài liệu chưa sẵn sàng. Vui lòng thử lại sau.'

    class Fake:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, **kwargs):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS', 'source_mode': 'SEARCH', 'source_urls': []}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'steps': [{'id': 'doc', 'tool': 'search_official_documents',
                            'arguments': {'query': 'miễn giảm học phí', 'search_intent': 'CONTENT',
                                          'source_mode': 'SEARCH', 'source_urls': []}, 'depends_on': []}]}
                    raise AssertionError('An outage must not invoke a paid composer or reviewer')
            return Invoker()

    def execute(**kwargs):
        evidence = {'call_id': kwargs['call_id'], 'name': kwargs['name'],
            'arguments': kwargs['arguments'], 'request_id': kwargs['request_id'],
            'output': {'status': 'ERROR', 'data': None, 'reference_links': [], 'missing_data': [outage]}}
        session_store.add_trace(kwargs['session_id'], evidence)
        return evidence['output'], evidence

    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path / 'outage.sqlite3'))
    monkeypatch.setattr(advisor, 'execute_tool', execute)
    sid = 'search-outage-' + uuid4().hex
    try:
        with db_session() as db:
            result = asyncio.run(advisor.answer('Quy định miễn giảm học phí thế nào?', None, db, sid))
        assert (result.status, result.summary) == ('ERROR', outage)
        assert not result.sections and not result.citations
    finally:
        session_store.delete(sid)
