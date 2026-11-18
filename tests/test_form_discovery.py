import json
from copy import deepcopy
import pytest
from app.agents import academic_tools, advisor
from app.services.knowledge_retrieval import HybridRetriever
from app.services.knowledge_answers import compact_reference_sections
from app.services.knowledge_navigation import navigation_link_candidates
from tests.test_source_discovery import article_archive
from tests.test_rag_chat import settings

QUERY = 'tôi muốn viết đơn xác nhận SV là con thương binh, bệnh binh thì biểu mẫu đâu'
TITLE = 'Đơn xác nhận SV là con thương binh, bệnh binh.docx'
URL = 'https://drive.google.com/file/d/fixture-form/view'


def form_archive(tmp_path):
    store, versions = article_archive(tmp_path, [
        ('3168', 'Biểu mẫu', 'Kho biểu mẫu dành cho sinh viên.'),
        ('form', TITLE, '#### Mẫu số 41\n\nGIẤY XÁC NHẬN\n\nĐang theo học tại cơ sở giáo dục\n\nHọ tên sinh viên:'),
    ])
    version = versions[TITLE]
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_document_id='article-3168' WHERE title='Biểu mẫu'")
        db.execute("UPDATE knowledge_documents SET kind='ATTACHMENT' WHERE id=(SELECT document_id FROM knowledge_document_versions WHERE id=?)", (version,))
        db.execute('UPDATE knowledge_document_versions SET source_url=?,source_article_ids=? WHERE id=?',
                   (URL, json.dumps(['3168']), version))
    return store, version


def test_form_without_embedded_url_returns_file_link_through_renderer(tmp_path, monkeypatch):
    store, version = form_archive(tmp_path)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query=QUERY, search_intent='FORM'))
    assert output['status'] == 'NEEDS_REVIEW' and output['data'] is None
    source = output['reference_links'][0]
    assert source['version_id'] == version and source['source_url'] == URL
    assert source['metadata']['origin_article_urls'] == ['https://dtdh.hnue.edu.vn/1014/3168']
    assert not source['metadata']['form_url']
    response = advisor._deterministic_response('test', 'test', [
        {'call_id': 'form', 'name': 'search_official_documents', 'arguments': {'query': QUERY}, 'output': output}])
    assert any(URL in section.items for section in response.sections)
    assert not any('Chưa tìm thấy liên kết' in section.content for section in response.sections)
    assert not any('Họ tên sinh viên' in section.content for section in response.sections)
    assert not response.citations


@pytest.mark.parametrize('change', ['revoked', 'missing_origin', 'external_url', 'failed', 'origin_revoked'])
def test_untrusted_or_unavailable_attachment_is_not_presented(tmp_path, change):
    store, version = form_archive(tmp_path)
    retriever = HybridRetriever(store)
    candidates = retriever.lexical(QUERY, review=True)
    with store.connection() as db:
        if change == 'revoked':
            db.execute("UPDATE knowledge_metadata_revisions SET verification_status='REVOKED' WHERE version_id=?", (version,))
        elif change == 'missing_origin':
            db.execute("UPDATE knowledge_document_versions SET source_article_ids='[]' WHERE id=?", (version,))
        elif change == 'external_url':
            db.execute("UPDATE knowledge_document_versions SET source_url='https://evil.example/form.docx' WHERE id=?", (version,))
        elif change == 'failed':
            db.execute("UPDATE knowledge_document_versions SET conversion_status='DOWNLOAD_FAILED' WHERE id=?", (version,))
        else:
            db.execute("UPDATE knowledge_metadata_revisions SET verification_status='REVOKED' WHERE version_id!=?", (version,))
    assert not any(item['version_id'] == version for item in retriever.discover_source_links(QUERY, candidates=candidates, search_intent='FORM'))


def test_form_renderer_rejects_changed_url_and_unrelated_form(tmp_path):
    store, _ = form_archive(tmp_path)
    source = HybridRetriever(store).discover_source_links(QUERY, search_intent='FORM')[0]
    assert compact_reference_sections(source, QUERY)[0]['items'] == [URL]
    assert not compact_reference_sections(source, 'mẫu đơn xin rút học phần ở đâu')[0]['items']
    source['source_url'] = 'https://drive.google.com/file/d/forged/view'
    assert not compact_reference_sections(source, QUERY)[0]['items']


def test_form_discovery_checks_archived_attachments_outside_ranked_candidates(tmp_path, monkeypatch):
    store, version = form_archive(tmp_path)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(
        None,
        academic_tools.OfficialDocumentSearchInput(
            query='Em bị mất giấy tờ rồi, cho em đơn xác nhận SV là con thương binh, bệnh binh',
            search_intent='FORM',
        ),
    )
    assert any(link['version_id'] == version for link in output['reference_links'])


def test_duplicate_form_titles_do_not_hide_procedure_source(tmp_path):
    store, _ = form_archive(tmp_path)
    query = 'Mẫu đăng ký sử dụng phòng học nộp trực tiếp ở đâu?'
    first = HybridRetriever(store).discover_source_links(QUERY, search_intent='FORM')[0]
    first['title'] = 'Mẫu Đăng ký sử dụng phòng học.docx'
    first['metadata']['title'] = first['title']
    duplicate = deepcopy(first)
    duplicate['version_id'] += 100
    duplicate['title'] = 'Mẫu đơn đăng kí sử dụng phòng học.docx'
    duplicate['source_url'] = 'https://drive.google.com/file/d/duplicate-room-form/view'
    duplicate['metadata']['title'] = duplicate['title']
    duplicate['metadata']['source_url'] = duplicate['source_url']
    article = {
        'version_id': 999, 'title': 'Quy trình tiếp nhận và xử lí nguyện vọng của sinh viên',
        'source_url': 'https://dtdh.hnue.edu.vn/1013/3172', 'chunk_id': 'article-room',
        'excerpt': ('Quy trình tiếp nhận\n\nBước 1: Sinh viên tải '
                    '[mẫu đăng ký sử dụng phòng học]('
                    'https://drive.google.com/file/d/room-form/view) và nộp trực tiếp.\n\n'
                    'Bước 2: Đơn vị tiếp nhận kiểm tra.').replace(chr(92) + 'n', chr(10)),
        'embedded_urls': ['https://drive.google.com/file/d/room-form/view'],
        'metadata': {'kind': 'ARTICLE'},
    }
    article['navigation_links'] = navigation_link_candidates(
        query, article['excerpt'], title=article['title'], source_url=article['source_url'])
    output = {'status': 'NEEDS_REVIEW', 'data': None,
              'reference_links': [first, duplicate, article]}
    assert 'Bước 1' in compact_reference_sections(article, query)[0]['content']
    response = advisor._deterministic_response('test', 'test', [
        {'call_id': 'forms', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output},
    ])
    visible = ' '.join(section.content + ' ' + ' '.join(section.items)
                       for section in response.sections)
    assert first['source_url'] in visible
    assert duplicate['source_url'] not in visible
    assert 'Bước 1' in visible
