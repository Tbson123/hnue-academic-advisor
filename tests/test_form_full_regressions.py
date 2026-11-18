import asyncio, json
from uuid import uuid4
import pytest
from app.agents import advisor
from app.agents.session_store import session_store
from app.services.knowledge_navigation import attachment_form_score, _form_query_clauses
from tests.test_document_synthesis import trace
from tests.test_rag_chat import db_session, settings

@pytest.mark.parametrize('query', ['Cho mẫu đăng ký thực tập C7, đừng gửi mẫu C8.', 'Cho mẫu đăng ký thực tập C7, không lấy mẫu C8.', 'Cho mẫu đăng ký thực tập C7. Không cần mẫu C8.'])
def test_excluded_alternative_does_not_discard_requested_form(query):
    assert attachment_form_score(query, 'Mẫu đăng ký thực tập C7.docx') > 0
    assert attachment_form_score(query, 'Mẫu đăng ký thực tập C8.docx') == 0

def test_exclusion_preserves_positive_request_and_negative_grade_purpose():
    assert _form_query_clauses('Đừng gửi mẫu đăng ký thực tập C8.') == []
    assert _form_query_clauses('Không cần mẫu đăng ký thực tập C8.') == []
    clauses = ' '.join(_form_query_clauses('Xin mẫu nghỉ học tạm thời và bảo lưu, chưa thôi học hẳn.'))
    assert 'nghỉ học tạm thời' in clauses and 'thôi học' not in clauses
    assert 'không đạt' in ' '.join(_form_query_clauses('Cho mẫu hủy học phần tự chọn không đạt.'))

class ProviderError(Exception):

    def __init__(self, code):
        self.code = code
        super().__init__('Provider unavailable')

@pytest.mark.parametrize('code,expected', [(503, 2), (429, 1), (400, 1)])
def test_only_transient_503_is_retried_once(code, expected):
    from app.services.gemini_invocation import invoke_with_transient_retry
    calls = []

    class Invoker:

        async def ainvoke(self, messages):
            calls.append(messages)
            raise ProviderError(code)
    with pytest.raises(ProviderError):
        asyncio.run(invoke_with_transient_retry(Invoker(), ['public source']))
    assert len(calls) == expected

def test_retry_stays_inside_callers_deadline():
    from app.services.gemini_invocation import invoke_with_transient_retry
    calls = []

    class Invoker:

        async def ainvoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise ProviderError(503)
            await asyncio.sleep(1)

    async def run():
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(invoke_with_transient_retry(Invoker(), []), timeout=0.02)
    asyncio.run(run())
    assert len(calls) == 1

def test_provider_synthesis_failure_keeps_archive_image_and_planner_recovers_once(monkeypatch, tmp_path):
    import langchain_google_genai
    calls = []

    class Fake:

        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, method=None):

            class Invoker:

                async def ainvoke(self, messages):
                    calls.append(schema.__name__)
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        if calls.count(schema.__name__) == 1:
                            raise ProviderError(503)
                        return {'intent': 'SOURCE_CONTENT', 'steps': [{'id': 'doc', 'tool': 'search_official_documents', 'arguments': {'query': 'Mẫu đăng ký thử nghiệm'}, 'depends_on': []}]}
                    raise ProviderError(503)
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path / 'rag.sqlite3'))

    def invoke(**kwargs):
        item = trace('Mẫu đăng ký thử nghiệm') | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        item['output']['reference_links'][0]['metadata']['reviewed_source'] = {'preview_kind': 'FORM', 'visual_review_status': 'PASS', 'table_preview': {'table_id': 'qa:source', 'title': 'Mẫu đăng ký thử nghiệm', 'preview_kind': 'FORM', 'images': [{'pdf_page': 1, 'role': 'TABLE_AND_CAPTION', 'url': '/api/knowledge/assets/' + 'a' * 64 + '.png'}]}}
        session_store.add_trace(kwargs['session_id'], item)
        return (item['output'], item)
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'full-regression-' + uuid4().hex
    try:
        with db_session() as db:
            response = asyncio.run(advisor.answer('Cho mẫu đăng ký thử nghiệm kèm ảnh.', None, db, sid))
        assert calls.count('ExecutionPlanProposal') == 2 and calls.count('DocumentAnswer') == 2
        assert calls.count('DialogueRoute') == 1
        images = [b for b in response.presentation_blocks if b.type == 'source_table']
        assert [b.table_id for b in images] == ['qa:source']
        assert response.status != 'OK' and (not response.citations)
        assert any((t['name'] == '__document_synthesis__' and t['output']['status'] == 'REJECTED' for t in response.tool_calls))
    finally:
        session_store.delete(sid)

def test_procedure_preview_keeps_source_images():
    from app.agents.presentation import _official_documents
    item = trace('Quy trình thử nghiệm')
    item['arguments'] = {'query': 'Gửi quy trình thử nghiệm'}
    item['output']['reference_links'][0]['metadata']['reviewed_source'] = {'source_sha256': 'b' * 64, 'preview_kind': 'PROCEDURE', 'visual_review_status': 'PASS', 'table_preview': {'table_id': 'qa:guide', 'title': 'Quy trình thử nghiệm', 'preview_kind': 'PROCEDURE', 'images': [{'pdf_page': 1, 'role': 'TABLE_AND_CAPTION', 'url': '/api/knowledge/assets/' + 'a' * 64 + '.png'}]}}
    blocks = _official_documents(item)
    assert len(blocks) == 1 and 'form_template_id' not in blocks[0].model_dump()



def test_navigation_links_use_requested_identifiers_not_excluded_ones():
    from app.services.knowledge_navigation import navigation_link_candidates
    excerpt = 'Mẫu đơn đăng ký thực tập C7: [Tải mẫu C7](https://hnue.edu.vn/forms/c7.docx).'
    assert navigation_link_candidates('Xin mẫu đơn đăng ký thực tập C7, không lấy C8.', excerpt)
    assert not navigation_link_candidates('Xin mẫu đơn đăng ký thực tập C8, không lấy C7.', excerpt)
    assert _form_query_clauses('Chưa hoàn thành chương trình, cho mẫu xác nhận kết quả học tập.')


def test_followup_context_keeps_titles_without_removed_capability_or_source_images():
    history = [{'role': 'assistant', 'content': {
        'sections': [], 'tool_calls': ['large trace'],
        'presentation_blocks': [
            {'type': 'source_table', 'title': 'Mẫu thử mới', 'form_template_id': 'a' * 64, 'images': ['large image']},
            {'type': 'source_table', 'title': 'Mẫu PDF thử', 'form_template_id': None},
        ],
    }}]
    content = advisor._conversation_for_finalizer(history)[0]['content']
    assert content['form_previews'] == [
        {'title': 'Mẫu thử mới'},
        {'title': 'Mẫu PDF thử'},
    ]
    assert 'images' not in content and 'tool_calls' not in content


@pytest.mark.parametrize('transport', ['local', 'remote', 'remote-only', 'remote-error'])
def test_provider_recovery_reuses_ranked_archive_titles(monkeypatch, tmp_path, transport):
    import langchain_google_genai
    from app.agents import academic_tools
    from app.services import knowledge_store
    from tests.test_form_discovery import form_archive

    store, version = form_archive(tmp_path)
    title = 'Mẫu đăng ký thử nghiệm mới'
    with store.connection() as archive:
        chunk = archive.execute("SELECT id FROM knowledge_chunks WHERE version_id=? AND level='PARENT' LIMIT 1", (version,)).fetchone()[0]
        archive.execute('INSERT INTO knowledge_reviewed_chunks(chunk_id,source_json) VALUES (?,?)',
            (chunk, json.dumps({'table_preview': {'title': title, 'preview_kind': 'FORM'}})))
    config = settings(store.path)
    config.knowledge_reranker_model_path = None if transport == 'remote-only' else 'qa-reranker'
    if transport != 'local':
        config.knowledge_inference_url = 'http://private-inference'
        config.knowledge_embedding_model_id = 'test-embedding'
        config.knowledge_reranker_model_id = 'test-reranker'
        config.knowledge_inference_token_file = tmp_path / 'private-token'
    monkeypatch.setattr(advisor, 'get_settings', lambda: config)
    monkeypatch.setattr(knowledge_store, 'knowledge_store_from_settings', lambda _: store)

    class Reranker:
        def score(self, query, titles):
            if transport == 'remote-error':
                raise RuntimeError('Private inference unavailable')
            return [1.0] * len(titles)

    if transport == 'local':
        monkeypatch.setattr(academic_tools, '_local_reranker', lambda _: Reranker())
    else:
        monkeypatch.setattr(academic_tools, 'RemoteKnowledgeModels', lambda *a, **k: Reranker())
        monkeypatch.setattr(academic_tools, '_local_reranker', lambda _: pytest.fail('Remote form-title ranking loaded old local model'))

    class Model:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS', 'search_requests': [{'query': 'Cho mẫu đơn đăng ký thử nghiệm mới.', 'search_intent': 'FORM'}]}
                    raise ProviderError(503)
            return Invoker()

    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Model)
    queries = []
    def invoke(**kwargs):
        queries.append(kwargs['arguments']['query'])
        output = {'status': 'UNKNOWN', 'data': None, 'reference_links': []}
        item = {'name': kwargs['name'], 'call_id': kwargs['call_id'], 'request_id': kwargs['request_id'],
            'arguments': kwargs['arguments'], 'output': output}
        session_store.add_trace(kwargs['session_id'], item)
        return output, item

    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'fallback-form-' + uuid4().hex
    try:
        with db_session() as db:
            asyncio.run(advisor.answer('Cho mẫu đơn đăng ký thử nghiệm mới.', None, db, sid))
        if transport == 'remote-error':
            assert len(queries) == 1
        else:
            assert len(queries) == 2 and queries[1].startswith(title)
    finally:
        session_store.delete(sid)
