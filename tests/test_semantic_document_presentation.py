import json
from copy import deepcopy
from uuid import uuid4

import pytest
import langchain_google_genai

from app.agents import advisor
from app.agents.session_store import session_store
from app.services.document_synthesis import build_source_outline, collect_sources
from tests.test_document_synthesis import trace
from tests.test_rag_chat import db_session, settings


def test_overview_keeps_late_parents_and_full_text_without_top_k_clipping():
    evidence = trace()
    first = evidence['output']['reference_links'][0]
    refs = []
    for index in range(14):
        ref = deepcopy(first)
        ref.update(chunk_id=f'parent-{index}', excerpt=('Nội dung mục cuối. ' * 400 if index == 13 else f'Mục {index}.'))
        refs.append(ref)
    evidence['output']['reference_links'] = refs
    before = deepcopy(evidence)
    sources = collect_sources([evidence], 'Tóm tắt nguồn đã chọn', source_mode='OVERVIEW')
    assert len(sources) == 14
    assert sources[-1]['text'] == refs[-1]['excerpt'].strip()
    assert len(sources[-1]['text']) > 6000
    assert evidence == before
    assert len(collect_sources([evidence], 'Tìm một nội dung')) == 8


def test_mixed_overview_preserves_verified_and_review_sources_separately():
    evidence = trace()
    evidence['output']['data'] = {'citation_report': {'status': 'VERIFIED'}, 'evidence': [{
        'citation': {'document_version_id': 2, 'chunk_id': 'verified', 'document_title': 'Văn bản đã kiểm chứng',
                     'source_url': 'https://dtdh.hnue.edu.vn/1013/456', 'excerpt': 'Nội dung đã kiểm chứng.'},
        'metadata': {'kind': 'ARTICLE'},
    }]}
    sources = collect_sources([evidence], 'Hai nguồn có gì', source_mode='OVERVIEW')
    assert [(s['chunk_id'], s['review_status']) for s in sources] == [('verified', 'OK'), ('section-1', 'NEEDS_REVIEW')]


@pytest.mark.asyncio
@pytest.mark.parametrize('provider', ['gemini', 'local'])
@pytest.mark.parametrize('presentation,chosen,provider_error', [
    ('TEXT', True, False), ('TEXT', True, True), ('TEXT', False, False), ('IMAGES', True, False),
])
async def test_semantic_presentation_and_source_selection(monkeypatch, tmp_path, presentation, chosen, provider_error, provider):
    original = trace()
    first = original['output']['reference_links'][0]
    first['metadata']['reviewed_source'] = {'table_preview': {'table_id': 'preview', 'title': 'Ảnh mẫu',
        'images': [{'url': '/api/knowledge/assets/'+'a'*64+'.png', 'pdf_page': 1, 'role': 'TABLE_AND_CAPTION'}]}}
    other = deepcopy(first)
    other.update(version_id=2, chunk_id='unrelated', source_url='https://dtdh.hnue.edu.vn/1013/456', title='Nguồn không được chọn')
    other['metadata']['reviewed_source']['table_preview']['table_id'] = 'other'
    original['output']['reference_links'].append(other)
    seen = {}
    stages = []

    class Fake:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    stages.append(schema.__name__)
                    if schema.__name__ == 'DialogueRoute':
                        assert provider == 'gemini', 'Local router must never delegate routing to Gemini'
                        return {'intent': 'BUSINESS', 'search_queries': ['hồ sơ sinh viên'], 'presentation': presentation}
                    if schema.__name__ == 'ExecutionPlanProposal':
                        return {'intent': 'SOURCE_CONTENT', 'steps': [{'id': 'docs', 'tool': 'search_official_documents',
                                'arguments': {'query': 'hồ sơ sinh viên'}, 'depends_on': []}]}
                    if schema.__name__ == 'DocumentReview':
                        draft = json.loads(messages[-1].content)['draft']
                        return {'checks': [{'point_index': i, 'supported': True, 'reason': 'Nội dung khớp đoạn nguồn giả lập được cấp.'}
                                           for i in range(len(draft['points']))]}
                    seen.update(json.loads(messages[1].content))
                    if provider_error:
                        raise RuntimeError('public QA provider failure')
                    return {'points': [{'question': 'Nộp ở đâu?', 'content': 'Nộp tại Văn phòng khoa.',
                                        'source_id': 'S1', 'paragraph_ids': ['P1']}] if chosen else [],
                            'image_source_ids': ['S1'] if chosen else [],
                            'unanswered': [] if chosen else ['Chưa tìm thấy nội dung phù hợp câu hỏi.']}
            return Invoker()

    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)
    config = settings(tmp_path/'rag.sqlite3')
    local_calls = []
    if provider == 'local':
        from tests.local_router_helpers import install_local_source_route
        local_calls = install_local_source_route(monkeypatch, config, query='hồ sơ sinh viên',
            intent='PREVIEW' if presentation == 'IMAGES' else 'CONTENT')
    monkeypatch.setattr(advisor, 'get_settings', lambda: config)

    def invoke(**kwargs):
        item = deepcopy(original) | {key: kwargs[key] for key in ('call_id', 'arguments', 'request_id')}
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item

    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    sid = 'semantic-presentation-' + uuid4().hex
    try:
        with db_session() as db:
            result = await advisor.answer('Nội dung hồ sơ sinh viên là gì?', None, db, sid)
        assert seen['presentation'] == presentation
        assert stages[0] == ('ExecutionPlanProposal' if provider == 'local' else 'DialogueRoute')
        if provider == 'local':
            assert len(local_calls) == 1 and 'DialogueRoute' not in stages
            assert stages.count('ExecutionPlanProposal') == 1
        assert seen['sources'][0]['source_url'] == first['source_url']
        images = [b for b in result.presentation_blocks if b.type == 'source_table']
        assert bool(images) == (presentation == 'IMAGES')
        if images:
            assert len(images) == 1 and images[0].source_url == first['source_url']
            assert [item.url for item in images[0].images] == [
                first['metadata']['reviewed_source']['table_preview']['images'][0]['url']]
        if chosen and not provider_error:
            urls = [item for section in result.sections for item in section.items if item.startswith('https://')]
            assert urls == [first['source_url']]
            assert other['source_url'] not in urls
        elif not chosen:
            assert result.status == 'UNKNOWN'
            assert result.citations == []
            assert not any(s.title == 'Nguồn tài liệu' for s in result.sections)
    finally:
        session_store.delete(sid)


def test_one_overview_point_can_bind_early_and_late_parent_evidence():
    from app.services.document_synthesis import DocumentAnswer, render_answer
    evidence = trace('La première section décrit le dépôt du dossier.')
    late = deepcopy(evidence['output']['reference_links'][0])
    late.update(chunk_id='late', excerpt='La dernière section prévoit 45 jours pour une autre démarche.')
    evidence['output']['reference_links'].append(late)
    sources = collect_sources([evidence], 'Tóm tắt nguồn', source_mode='OVERVIEW')
    answer = DocumentAnswer(points=[{'question': 'Các nhóm thủ tục', 'content': 'Nộp hồ sơ; thủ tục còn lại có thời gian 45 ngày.',
        'source_id': 'S1', 'paragraph_ids': ['P1'], 'additional_sources': [{'source_id': 'S2', 'paragraph_ids': ['P1']}]}])
    sections = render_answer(answer, sources)
    assert '45' in sections[0].content
    assert sections[-1].items == [late['source_url']]
    bad = answer.model_copy(deep=True)
    bad.points[0].additional_sources[0].paragraph_ids = ['forged']
    with pytest.raises(ValueError, match='UNKNOWN_PARAGRAPH'):
        render_answer(bad, sources)
    bad.points[0].additional_sources = []
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(bad, sources)


def test_native_schema_avoids_nested_decoder_bound_but_retains_python_limit():
    from pydantic import ValidationError
    from app.services.document_synthesis import DocumentAnswer, DocumentPoint
    schema = DocumentAnswer.model_json_schema()['$defs']['DocumentPoint']['properties']['additional_sources']
    assert 'maxItems' not in schema
    with pytest.raises(ValidationError):
        DocumentPoint(question='Tổng quan', content='Nội dung đã lưu.', source_id='S1', paragraph_ids=['P1'],
            additional_sources=[{'source_id': 'S2', 'paragraph_ids': ['P1']}] * 128)


def test_multiple_searches_do_not_discard_fourth_ranked_parent_before_synthesis():
    evidence = trace()
    refs = []
    for index in range(5):
        ref = deepcopy(evidence['output']['reference_links'][0])
        ref.update(chunk_id=f'part-{index}', excerpt=f'Chữ trong mục {index}.')
        refs.append(ref)
    evidence['output']['reference_links'] = refs
    second = deepcopy(evidence)
    second['call_id'] = 'second-search'
    sources = collect_sources([evidence, second], 'Câu hỏi cùng chủ đề')
    assert [s['chunk_id'] for s in sources] == [f'part-{i}' for i in range(5)]
    assert len({(s['reference']['version_id'], s['chunk_id']) for s in sources}) == 5


def test_outline_keeps_two_documents_and_sibling_groups_in_original_order():
    sources = [
        {'id': 'S1', 'source_url': 'https://example.test/one', 'title': 'Văn bản A',
         'section': 'Văn bản A > Mục chính > Nhánh thứ nhất > Chi tiết a'},
        {'id': 'S2', 'source_url': 'https://example.test/two', 'title': 'Văn bản B',
         'section': 'Văn bản B > Mục chính > Nhánh thứ nhất'},
        {'id': 'S3', 'source_url': 'https://example.test/one', 'title': 'Văn bản A',
         'section': 'Văn bản A > Mục chính > Nhánh thứ hai'},
        {'id': 'S4', 'source_url': 'https://example.test/one', 'title': 'Văn bản A',
         'section': 'Văn bản A > Mục chính > Nhánh thứ nhất > Chi tiết b'},
    ]
    before = deepcopy(sources)
    assert build_source_outline(sources) == [
        {'source_url': 'https://example.test/one', 'title': 'Văn bản A', 'sections': [
            {'path': ['Mục chính', 'Nhánh thứ nhất'], 'source_ids': ['S1', 'S4']},
            {'path': ['Mục chính', 'Nhánh thứ hai'], 'source_ids': ['S3']},
        ]},
        {'source_url': 'https://example.test/two', 'title': 'Văn bản B', 'sections': [
            {'path': ['Mục chính', 'Nhánh thứ nhất'], 'source_ids': ['S2']},
        ]},
    ]
    assert sources == before


def test_outline_preserves_flat_sections_and_empty_intro_without_inventing_labels():
    sources = [
        {'id': 'S1', 'source_url': 'https://example.test/one', 'title': 'Văn bản', 'section': 'VĂN BẢN'},
        {'id': 'S2', 'source_url': 'https://example.test/one', 'title': 'Văn bản', 'section': 'Một mục độc lập'},
        {'id': 'S3', 'source_url': 'https://example.test/one', 'title': 'Văn bản', 'section': None},
        {'id': 'S3', 'source_url': 'https://example.test/one', 'title': 'Văn bản', 'section': None},
    ]
    before = deepcopy(sources)
    assert build_source_outline(sources)[0]['sections'] == [
        {'path': [], 'source_ids': ['S1', 'S3']},
        {'path': ['Một mục độc lập'], 'source_ids': ['S2']},
    ]
    assert sources == before and build_source_outline([]) == []


def test_outline_does_not_drop_chapter_when_path_has_no_document_title():
    sources = [{'id': f'S{i}', 'source_url': 'https://example.test/rules', 'title': 'Quy chế',
                'section': f'Chương {chapter} > Điều 1'} for i, chapter in enumerate(['I', 'II'], 1)]
    assert build_source_outline(sources)[0]['sections'] == [
        {'path': ['Chương I', 'Điều 1'], 'source_ids': ['S1']},
        {'path': ['Chương II', 'Điều 1'], 'source_ids': ['S2']},
    ]
