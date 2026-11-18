import asyncio
import json
from copy import deepcopy
from uuid import uuid4

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from app.services.knowledge_navigation import source_scope_matches_query
from tests.test_rag_chat import db_session, settings
from tests.test_form_previews import preview_archive


def trace(text='Sinh viên nộp hồ sơ tại Văn phòng khoa. Không tự động được miễn học phí.'):
    return {'call_id': 'docs', 'name': 'search_official_documents',
            'arguments': {'query': 'hồ sơ miễn học phí'}, 'output': {
                'status': 'NEEDS_REVIEW', 'data': None,
                'missing_data': ['Nguồn đã lưu chưa được xác minh hiệu lực hiện hành.'],
                'reference_links': [{'title': 'Hồ sơ miễn học phí', 'version_id': 1,
                    'chunk_id': 'section-1', 'source_url': 'https://dtdh.hnue.edu.vn/1014/123',
                    'excerpt': text, 'metadata': {'kind': 'ARTICLE'}}]}}


def test_compound_form_question_keeps_distinct_queries():
    query = 'Em là con bệnh binh, đã nộp học phí, hồ sơ miễn giảm trễ thì có được hoàn tiền không và dùng mẫu đơn nào?'
    plan = advisor.ExecutionPlan(steps=[
        advisor.PlanStep(id='policy', tool='search_official_documents', arguments={'query': 'con bệnh binh miễn học phí nộp muộn hoàn tiền'}),
        advisor.PlanStep(id='form', tool='search_official_documents', arguments={'query': 'mẫu đơn xác nhận sinh viên con bệnh binh'}),
        advisor.PlanStep(id='rules', tool='lookup_academic_rules', arguments={}),
    ])
    result = advisor._augment_execution_plan(query, plan)
    assert [step.arguments['query'] for step in result.steps] == [step.arguments['query'] for step in plan.steps[:2]]
    assert all(step.tool == 'search_official_documents' for step in result.steps)


def test_title_alone_does_not_certify_or_reject_audience():
    from app.services.document_synthesis import collect_sources
    evidence = trace()
    evidence['output']['reference_links'][0]['title'] = 'Học phí đối với lưu học sinh nước ngoài'
    query = 'Em bảo lưu một năm rồi quay lại học, học phí thế nào?'
    # Without verified scope, retrieval is a candidate, not an eligibility decision.
    assert source_scope_matches_query(query, evidence['output']['reference_links'][0])
    sources = collect_sources([evidence], query)
    assert sources[0]['source_scope'] == {}
    assert sources[0]['review_status'] == 'NEEDS_REVIEW'


def test_document_synthesis_checks_quotes_numbers_and_keeps_source_links():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    evidence = [trace()]
    before = deepcopy(evidence)
    sources = collect_sources(evidence, 'Hồ sơ nộp ở đâu?')
    output = DocumentAnswer(points=[{'question': 'Nộp hồ sơ ở đâu?',
        'content': 'Nộp hồ sơ tại Văn phòng khoa; việc miễn học phí không tự động.',
        'source_id': sources[0]['id'], 'paragraph_ids': ['P1']}], unanswered=['Nộp muộn có được hoàn tiền không?'])
    sections = render_answer(output, sources)
    assert sections[0].items == []
    assert sections[-1].items == ['https://dtdh.hnue.edu.vn/1014/123']
    assert sections[0].evidence_tool_call_ids == ['docs']
    assert 'không tự động' in sections[0].content.lower()
    assert sources[0]['text'] == before[0]['output']['reference_links'][0]['excerpt']
    assert any('Chưa đủ nguồn' in section.content for section in sections)
    assert evidence == before
    for changes in [{'source_id': 'made-up'}, {'paragraph_ids': ['forged']},
                    {'content': 'Được hoàn trong 30 ngày.'}, {'content': 'Nộp tại https://fake.example'}]:
        bad = output.model_copy(deep=True)
        bad.points[0] = bad.points[0].model_copy(update=changes)
        with pytest.raises(ValueError):
            render_answer(bad, sources)


def test_long_source_keeps_whole_paragraph_and_exception_for_synthesis():
    from app.services.document_synthesis import collect_sources
    text = 'Sinh viên được xem xét hỗ trợ ' + 'theo các điều kiện đã thông báo ' * 40 + '. Không áp dụng tự động.'
    sources = collect_sources([trace(text)], 'Hỗ trợ học phí?')
    assert sources and sources[0]['text'] == text
    assert 'Không áp dụng tự động.' in sources[0]['text']


def test_unreviewed_document_answer_is_synthesized_but_never_certifies_policy(monkeypatch, tmp_path):
    import langchain_google_genai
    from app.services.document_synthesis import DocumentAnswer
    calls = []
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    calls.append(schema.__name__)
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'steps': [{'id': 'doc', 'tool': 'search_official_documents',
                                          'arguments': {'query': 'hồ sơ miễn học phí'}, 'depends_on': []}]}
                    if schema.__name__ == 'DocumentRepair':
                        return {'points': []}
                    return DocumentAnswer(points=[{'question': 'Có được hoàn tiền?', 'content': 'Được hoàn tiền.', 'source_id': 'S1', 'paragraph_ids': []},
                        {'question': 'Nộp hồ sơ ở đâu?',
                        'content': 'Hồ sơ nộp tại Văn phòng khoa; không tự động được miễn học phí.',
                        'source_id': 'S1', 'paragraph_ids': ['P1']}])
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path / 'rag.sqlite3'))
    def invoke(**kwargs):
        item = trace() | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'synthesis-' + uuid4().hex
    try:
        with db_session() as db:
            result = asyncio.run(advisor.answer('Hồ sơ miễn học phí nộp ở đâu?', None, db, sid))
        assert calls == ['DialogueRoute', 'ExecutionPlanProposal', 'DocumentAnswer', 'DocumentReview', 'DocumentRepair']
        assert result.status != 'OK'
        assert 'Theo nguồn đã lưu' in result.sections[0].content
        assert any('Có được hoàn tiền?' in section.items for section in result.sections)
        assert not any('Được hoàn tiền.' in section.content for section in result.sections)
        assert result.summary == ''
        assert result.missing_inputs and not result.citations
        assert any(section.items == ['https://dtdh.hnue.edu.vn/1014/123'] for section in result.sections)
    finally:
        session_store.delete(sid)


def test_collection_label_does_not_overwrite_source_title_or_scope():
    from app.services.document_synthesis import collect_sources
    evidence = trace()
    ref = evidence['output']['reference_links'][0]
    ref['title'] = 'Phụ lục II: Đơn miễn giảm học phí - mầm non, phổ thông công lập'
    ref['metadata'] = {'reviewed_source': {'source_scope': {'collection': 'Giáo dục đại học'}}}
    sources = collect_sources([evidence], 'Mẫu đơn miễn giảm học phí')
    assert sources[0]['title'] == ref['title']
    assert sources[0]['source_scope'] == {'collection': 'Giáo dục đại học'}
    assert sources[0]['review_status'] == 'NEEDS_REVIEW'
    assert 'eligible' not in sources[0]


def test_summary_keeps_condition_and_complete_context_remains_in_evidence():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    text = 'Sinh viên được xem xét hỗ trợ.\n\nChỉ áp dụng khi đã có hồ sơ được duyệt.'
    sources = collect_sources([trace(text)], 'Hỗ trợ học phí?')
    output = DocumentAnswer(points=[{'question': 'Hỗ trợ học phí?',
        'content': 'Chỉ được xem xét hỗ trợ khi hồ sơ đã được duyệt.',
        'source_id': 'S1', 'paragraph_ids': ['P1', 'P2']}])
    sections = render_answer(output, sources)
    assert output.points[0].content in sections[0].content
    assert not any(section.content == text for section in sections)
    assert sources[0]['text'] == text
    assert sources[0]['paragraphs'][1]['text'] == 'Chỉ áp dụng khi đã có hồ sơ được duyệt.'


@pytest.mark.parametrize('failure', ['planner503', 'planner402', 'planner429', 'schema', 'quote'])
def test_failed_model_keeps_source_without_spending_extra_calls(monkeypatch, tmp_path, failure):
    import langchain_google_genai
    from app.services.document_synthesis import DocumentAnswer
    calls = []
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    calls.append(schema.__name__)
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        if failure.startswith('planner'): raise RuntimeError({'planner503': '503 UNAVAILABLE', 'planner402': '402 RESOURCE_EXHAUSTED prepayment credits depleted', 'planner429': '429 rate limit'}[failure])
                        return {'steps': [{'id': 'doc', 'tool': 'search_official_documents',
                                          'arguments': {'query': 'hồ sơ học bổng'}, 'depends_on': []}]}
                    if schema.__name__ == 'DocumentRepair':
                        return {'points': []}
                    if failure == 'schema': return {'invented': 'bad shape'}
                    return DocumentAnswer(points=[{'question': 'Nộp ở đâu?', 'content': 'Được miễn tự động.',
                                                  'source_id': 'S1', 'paragraph_ids': ['made-up']}])
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path/'rag.sqlite3'))
    def invoke(**kwargs):
        item = trace() | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'failed-doc-' + uuid4().hex
    try:
        with db_session() as db: result = asyncio.run(advisor.answer('Hồ sơ học bổng nộp ở đâu?', None, db, sid))
        assert calls.count('ExecutionPlanProposal') == 1
        assert calls.count('DialogueRoute') == 1
        assert calls.count('DocumentAnswer') == (0 if failure.startswith('planner') else 1)
        assert calls.count('DocumentReview') == (1 if failure == 'quote' else 0)
        assert calls.count('DocumentRepair') == (1 if failure == 'quote' else 0)
        assert result.status != 'OK'
        assert 'Được miễn tự động.' not in ' '.join(s.content for s in result.sections)
        if failure == 'quote':
            assert not any(s.title == 'Nguồn tài liệu' for s in result.sections)
            assert result.status == 'UNKNOWN'
        else:
            assert any('https://dtdh.hnue.edu.vn/1014/123' in s.items for s in result.sections)
        if failure.startswith('planner'):
            assert 'dự phòng' in result.summary
        elif failure == 'schema':
            assert 'Chưa chọn và diễn giải' in result.summary
        else:
            assert 'Chưa đủ căn cứ' in result.summary
            assert any(section.title == 'Phần chưa đủ căn cứ' for section in result.sections)
            assert not any(section.content.startswith('Trích đoạn') for section in result.sections)
    finally:
        session_store.delete(sid)


@pytest.mark.parametrize('select_source', [True, False, 'invalid', 'image-only', 'bad-image'])
def test_synthesis_shows_only_images_bound_to_selected_source(monkeypatch, tmp_path, select_source):
    import langchain_google_genai
    from app.services.document_synthesis import DocumentAnswer
    original = trace()
    first = original['output']['reference_links'][0]
    first['metadata']['reviewed_source'] = {'table_preview': {'table_id': 'selected', 'title': 'Ảnh nguồn đã chọn',
        'images': [{'url': '/api/knowledge/assets/'+'a'*64+'.png', 'pdf_page': 1, 'role': 'TABLE_AND_CAPTION'},
                   {'url': '/api/knowledge/assets/'+'b'*64+'.png', 'pdf_page': 2, 'role': 'LINKED_CONTEXT'}]}}
    other = deepcopy(first)
    other.update(title='Nguồn khác', chunk_id='other', version_id=2, source_url='https://dtdh.hnue.edu.vn/1014/456')
    other['metadata']['reviewed_source']['table_preview'].update(table_id='other', title='Ảnh nguồn khác')
    original['output']['reference_links'].append(other)
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'steps': [{'id': 'doc', 'tool': 'search_official_documents',
                                          'arguments': {'query': 'hồ sơ học bổng'}, 'depends_on': []}]}
                    if schema.__name__ == 'DocumentRepair':
                        return {'points': []}
                    if not select_source:
                        return DocumentAnswer(unanswered=['Chưa xác định nguồn phù hợp với đối tượng áp dụng.'])
                    if select_source == 'image-only':
                        return DocumentAnswer(image_source_ids=['S1'])
                    if select_source == 'bad-image':
                        return DocumentAnswer(points=[{'question': 'Nộp hồ sơ ở đâu?',
                            'content': 'Nộp tại Văn phòng khoa; không miễn tự động.',
                            'source_id': 'S1', 'paragraph_ids': ['P1']}], image_source_ids=['S999'])
                    if select_source == 'invalid':
                        return DocumentAnswer(points=[{'question': 'Nguồn nào phù hợp?', 'content': 'Chưa xác định.',
                            'source_id': 'S1', 'paragraph_ids': ['forged']}])
                    return DocumentAnswer(points=[{'question': 'Nộp hồ sơ ở đâu?',
                        'content': 'Hồ sơ nộp tại Văn phòng khoa; không được miễn tự động.',
                        'source_id': 'S1', 'paragraph_ids': ['P1']}])
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path/'rag.sqlite3'))
    def invoke(**kwargs):
        item = deepcopy(original) | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'selected-doc-' + uuid4().hex
    try:
        with db_session() as db: result = asyncio.run(advisor.answer('Hồ sơ học bổng nộp ở đâu?', None, db, sid))
        pictures = [block for block in result.presentation_blocks if block.type == 'source_table']
        expected_image = select_source is True or select_source in ('image-only', 'bad-image')
        assert len(pictures) == (1 if expected_image else 0)
        if expected_image:
            assert pictures[0].table_id == 'selected'
            assert [image.pdf_page for image in pictures[0].images] == [1, 2]
            assert not any(section.title.startswith('Trích nguồn:') for section in result.sections)
        assert len(original['output']['reference_links']) == 2
        assert not any('Nguồn khác' == section.title for section in result.sections)
        if select_source == 'invalid':
            assert any('Nguồn nào phù hợp?' in section.items for section in result.sections)
    finally:
        session_store.delete(sid)


def test_prepaid_balance_failure_is_distinct_from_model_rate_limit():
    category, message = advisor._terminal_model_failure(RuntimeError('402 RESOURCE_EXHAUSTED prepayment credits depleted'))
    assert category == 'BILLING' and 'số dư' in message
    assert advisor._terminal_model_failure(RuntimeError('429 rate limit'))[0] == 'QUOTA'


def test_return_after_leave_search_preserves_user_wording():
    query = 'Em muốn quay lại học sau bảo lưu thì làm đơn nào?'
    plan = advisor.ExecutionPlan(steps=[advisor.PlanStep(id='doc',
        tool='search_official_documents', arguments={'query': query})])
    result = advisor._augment_execution_plan(query, plan)
    assert result.steps[0].arguments == {'query': query}
    # Semantic wording comes from the planner, never from a phrase/alias table.
    focused = 'Mẫu đơn xin trở lại học tiếp sau nghỉ học tạm thời'
    plan.steps[0].arguments['query'] = focused
    result = advisor._augment_execution_plan(query, plan)
    assert result.steps[0].arguments['query'] == focused


def test_summary_does_not_echo_whole_source_paragraph():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    text = 'Sinh viên nộp hồ sơ tại Văn phòng khoa. Không tự động được miễn học phí.'
    sources = collect_sources([trace(text)], 'Hồ sơ nộp ở đâu?')
    output = DocumentAnswer(points=[{'question': 'Hồ sơ nộp ở đâu?',
        'content': 'Nộp tại Văn phòng khoa; không được miễn học phí tự động.',
        'source_id': 'S1', 'paragraph_ids': ['P1']}])
    sections = render_answer(output, sources)
    assert not any(section.content == text for section in sections)
    assert sources[0]['text'] == text
    assert any(section.title == 'Nguồn tài liệu' and 'Hồ sơ miễn học phí' in section.content for section in sections)


def test_named_document_does_not_trigger_a_keyword_runtime_override():
    query = 'Em bị buộc thôi học thì có phải hoàn trả hỗ trợ theo Nghị định 116 không?'
    plan = advisor.ExecutionPlan(steps=[advisor.PlanStep(id='doc', tool='search_official_documents', arguments={'query': query})])
    result = advisor._augment_execution_plan(query, plan)
    assert [step.tool for step in result.steps] == ['search_official_documents']
    assert result.steps[0].arguments['query'] == query
    unrelated = advisor.ExecutionPlan(steps=[advisor.PlanStep(id='rules', tool='lookup_academic_rules', arguments={})])
    assert advisor._augment_execution_plan(query, unrelated).steps[0].tool == 'lookup_academic_rules'


def test_year_title_does_not_invent_verified_applicability_metadata():
    from app.services.document_synthesis import collect_sources
    evidence = trace()
    ref = evidence['output']['reference_links'][0]
    ref['title'] = 'Mức thu học phí năm học 2023 - 2024'
    sources = collect_sources([evidence], 'Bảng học phí năm học 2024-2025')
    assert sources[0]['source_scope'] == {}
    assert sources[0]['review_status'] == 'NEEDS_REVIEW'
    assert ref['metadata'] == {'kind': 'ARTICLE'}


def test_certificate_policy_preserves_focused_planner_queries():
    query = 'Em là hộ nghèo, giấy xác nhận phải nộp một lần hay nộp lại mỗi học kỳ?'
    searches = ['Điều kiện hồ sơ hộ nghèo và thời hạn hiệu lực giấy xác nhận', 'Hướng dẫn nộp hồ sơ theo học kỳ']
    plan = advisor.ExecutionPlan(steps=[advisor.PlanStep(id=str(i), tool='search_official_documents',
        arguments={'query': text}) for i, text in enumerate(searches)])
    result = advisor._augment_execution_plan(query, plan)
    assert [step.arguments['query'] for step in result.steps] == searches


def test_answer_can_reference_all_needed_paragraphs_and_document_identifier():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    evidence = trace('Điều kiện A.\n\nĐiều kiện B.\n\nĐiều kiện C.\n\nĐiều kiện D.')
    evidence['output']['reference_links'][0]['title'] = 'Văn bản 116/2020'
    sources = collect_sources([evidence], 'Văn bản 116 có các điều kiện gì?')
    answer = DocumentAnswer(points=[{'question': 'Văn bản 116 có các điều kiện gì?',
        'content': 'Theo văn bản 116/2020, các điều kiện gồm A, B, C và D.',
        'source_id': 'S1', 'paragraph_ids': ['P1', 'P2', 'P3', 'P4']}])
    sections = render_answer(answer, sources)
    assert answer.points[0].content in sections[0].content
    assert len(sources[0]['paragraphs']) == 4
    answer.points[0].content = 'Được giải quyết trong 99 ngày.'
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(answer, sources)


@pytest.mark.parametrize('purpose,question', [
    ('FORM', 'Em cần tìm mẫu đơn cho thủ tục của em.'),
    ('CONTENT', 'Ai phê duyệt hồ sơ sau khi khoa đã ký đơn?'),
])
def test_planner_form_names_come_from_active_archive_metadata(monkeypatch, preview_archive, purpose, question):
    import langchain_google_genai
    from scripts.import_form_previews import import_form_previews
    store, manifest, assets, record = preview_archive
    import_form_previews(store, manifest, assets)
    prompts = []
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS', 'search_requests': [
                            {'query': question, 'search_intent': purpose}]}
                    prompts.append(messages[-1].content)
                    raise RuntimeError('503 UNAVAILABLE')
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(store.path))
    def invoke(**kwargs):
        item = trace() | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    for revoked in (False, True):
        if revoked:
            with store.connection() as archive:
                archive.execute('UPDATE knowledge_metadata_revisions SET verification_status=? WHERE version_id=(SELECT MAX(id) FROM knowledge_document_versions WHERE title=?)',
                    ('REVOKED', record['filename']))
        sid = 'form-catalog-' + uuid4().hex
        try:
            with db_session() as db:
                asyncio.run(advisor.answer(question, None, db, sid))
            assert (record['filename'].removesuffix('.docx') in prompts[-1]) is (not revoked and purpose=='FORM')
        finally:
            session_store.delete(sid)


@pytest.mark.parametrize('has_source', [False, True])
def test_empty_form_query_uses_local_ranked_caption_once(monkeypatch, preview_archive, has_source):
    import langchain_google_genai
    from app.agents import academic_tools
    from app.services.document_synthesis import DocumentAnswer
    from scripts.import_form_previews import import_form_previews
    store, manifest, assets, record = preview_archive
    import_form_previews(store, manifest, assets)
    config = settings(store.path)
    config.knowledge_reranker_model_path = 'fixture-local-model'
    monkeypatch.setattr(advisor, 'get_settings', lambda: config)
    ranked = []
    class Reranker:
        def score(self, question, texts):
            ranked.extend(texts)
            return [1.0] * len(texts)
    monkeypatch.setattr(academic_tools, '_local_reranker', lambda _: Reranker())
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS', 'search_requests': [
                            {'query': 'mẫu đơn cho thủ tục của em', 'search_intent': 'FORM'}]}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'steps': [{'id': 'docs', 'tool': 'search_official_documents',
                            'arguments': {'query': 'mẫu đơn cho thủ tục của em', 'search_intent': 'FORM'}}]}
                    return DocumentAnswer(points=[{'question': 'Mẫu nào để tham khảo?',
                        'content': 'Xem mẫu trong nguồn đã lưu.', 'source_id': 'S1', 'paragraph_ids': ['P1']}])
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    calls = []
    def invoke(**kwargs):
        assert kwargs['arguments']['search_intent'] == 'FORM'
        calls.append(kwargs['arguments']['query'])
        item = trace() | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        if len(calls) == 1 and not has_source:
            item['output'] = {'status': 'UNKNOWN', 'data': None, 'reference_links': []}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'ranked-caption-' + uuid4().hex
    try:
        with db_session() as db:
            result = asyncio.run(advisor.answer('Em muốn tìm mẫu đơn cho thủ tục của em.', None, db, sid))
        assert len(calls) == (1 if has_source else 2)
        if not has_source:
            assert ranked[0] in calls[1]
            assert 'mẫu đơn cho thủ tục của em' in calls[1]
            assert 'Em muốn tìm mẫu đơn cho thủ tục của em.' not in calls[1]
        assert result.status != 'OK'
    finally:
        session_store.delete(sid)


def test_ok_document_without_verified_citation_report_is_not_model_evidence():
    from app.services.document_synthesis import collect_sources
    evidence = trace()
    evidence['output']['status'] = 'OK'
    assert collect_sources([evidence], 'Hồ sơ nộp ở đâu?') == []


def test_semantic_source_intent_cannot_use_default_profile_policy(monkeypatch, tmp_path):
    import langchain_google_genai
    from app.services.document_synthesis import DocumentAnswer
    query = 'Tài liệu nói em cần thực hiện những điều kiện gì?'
    tools = []
    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'intent': 'SOURCE_CONTENT', 'steps': [
                            {'id': 'rules', 'tool': 'lookup_academic_rules', 'arguments': {}}]}
                    return DocumentAnswer(points=[{'question': 'Điều kiện thực hiện là gì?',
                        'content': 'Nộp hồ sơ tại Văn phòng khoa; không được miễn tự động.',
                        'source_id': 'S1', 'paragraph_ids': ['P1']}])
            return Invoker()
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    monkeypatch.setattr(advisor, 'get_settings', lambda: settings(tmp_path/'rag.sqlite3'))
    def invoke(**kwargs):
        tools.append(kwargs['name'])
        item = trace() | {'call_id': kwargs['call_id'], 'arguments': kwargs['arguments'], 'request_id': kwargs['request_id']}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item
    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid='semantic-source-'+uuid4().hex
    try:
        with db_session() as db:
            result=asyncio.run(advisor.answer(query, None, db, sid))
        assert tools == ['search_official_documents']
        assert result.status != 'OK'
        assert any('Theo nguồn đã lưu' in section.content for section in result.sections)
    finally:
        session_store.delete(sid)


def test_repeated_question_groups_explanations_without_losing_evidence():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    first = trace()
    second = deepcopy(first)
    ref = second['output']['reference_links'][0]
    second['call_id'] = 'other-doc'
    ref.update(version_id=2, chunk_id='other-chunk', source_url='https://dtdh.hnue.edu.vn/1014/456')
    sources = collect_sources([first, second], 'Hồ sơ nộp ở đâu?')
    answer = DocumentAnswer(points=[{'question': 'Hồ sơ nộp ở đâu?',
        'content': 'Nộp tại Văn phòng khoa; không miễn học phí tự động.',
        'source_id': s['id'], 'paragraph_ids': ['P1']} for s in sources])
    sections = render_answer(answer, sources)
    points = [section for section in sections if section.title == 'Hồ sơ nộp ở đâu?']
    assert len(points) == 1
    assert points[0].content.count('Theo nguồn đã lưu:') == 1
    assert points[0].evidence_tool_call_ids == ['docs', 'other-doc']
    assert points[0].items == []
    assert sections[-1].items == [source['source_url'] for source in sources]
    assert len([section for section in sections if section.title == 'Nguồn tài liệu']) == 1


def test_long_document_is_summarized_without_losing_title_link_or_unknown_parts():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    text = ('Nội dung quy trình tham khảo cần được đối chiếu theo đối tượng và hồ sơ. ' * 30
        + '\n\nChỉ giải quyết khi hồ sơ đã được duyệt.')
    evidence = [trace(text)]
    before = deepcopy(evidence)
    sources = collect_sources(evidence, 'Hồ sơ xử lý thế nào?')
    answer = DocumentAnswer(points=[{'question': 'Hồ sơ xử lý thế nào?',
        'content': 'Đối chiếu quy trình theo đối tượng và hồ sơ; chỉ giải quyết khi hồ sơ đã được duyệt.',
        'source_id': 'S1', 'paragraph_ids': ['P1', 'P2']}], unanswered=['Thời gian giải quyết là bao lâu?'])
    sections = render_answer(answer, sources)
    assert sum(len(section.content) for section in sections) < len(text) / 3
    assert any(section.title == 'Nguồn tài liệu' and 'Hồ sơ miễn học phí' in section.content and section.items ==
        ['https://dtdh.hnue.edu.vn/1014/123'] for section in sections)
    assert any(section.title == 'Phần chưa đủ căn cứ' and section.items == answer.unanswered
        for section in sections)
    assert evidence == before and sources[0]['text'] == text
