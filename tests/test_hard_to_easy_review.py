"""Independent review: hard near misses through easier safety/control cases.

Synthetic in-memory application DBs and temp RAG archives only. No real users.
"""
import json
from pathlib import Path
from uuid import uuid4

import pytest
from app.agents import academic_tools, advisor
from app.agents.session_store import session_store
from app.services.knowledge_answers import compact_reference_sections
from app.services.knowledge_navigation import attachment_form_score, trusted_source_reference
from app.services.knowledge_retrieval import HybridRetriever
from app.services.knowledge_store import KnowledgeStore
from app.services.academic import GPAService
from tests.test_source_discovery import article_archive
from tests.test_rag_chat import settings
from tests.test_api import api_client

NEAR_MISSES = [
    ('mẫu đơn miễn thi môn Tin học', 'Mẫu đơn xin Miễn học - Miễn Thi môn Ngoại Ngữ.docx'),
    ('mẫu đơn xin miễn học Tiếng Việt', 'Mẫu đơn xin Miễn học - Miễn Thi môn Ngoại Ngữ.docx'),
    ('mẫu đơn xác nhận kết quả học tập', 'Mẫu đơn xin xác nhận hoàn thành chương trình học tập.docx'),
    ('mẫu đơn chuyển điểm sang chương trình 2', 'Mẫu đơn đề nghị chuyển điểm sang chương trình khác.docx'),
]


def attachment_archive(tmp_path, title):
    store, versions = article_archive(tmp_path, [
        ('3168', 'Biểu mẫu', 'Kho biểu mẫu dành cho sinh viên.'),
        ('form', title, '# ' + title + '\n\nGIẤY XÁC NHẬN\n\nHọ tên sinh viên:'),
    ])
    version = versions[title]
    url = 'https://drive.google.com/file/d/review-fixture-form/view'
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_document_id='article-3168' WHERE title='Biểu mẫu'")
        db.execute("UPDATE knowledge_documents SET kind='ATTACHMENT' WHERE id=(SELECT document_id FROM knowledge_document_versions WHERE id=?)", (version,))
        db.execute('UPDATE knowledge_document_versions SET source_url=?,source_article_ids=? WHERE id=?',
                   (url, json.dumps(['3168']), version))
    return store, version, url


@pytest.mark.parametrize('query,title', NEAR_MISSES)
def test_hard_wrong_purpose_does_not_display_download_link(tmp_path, monkeypatch, query, title):
    """Correct archived provenance does not make a different form appropriate."""
    store, version, url = attachment_archive(tmp_path, title)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='FORM'))
    response = advisor._deterministic_response('review', 'review', [
        {'call_id': 'source', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output}])
    first_sections = [s for s in response.sections if s.title != 'Nguồn và giới hạn']
    assert not any(url in section.items for section in first_sections), {
        'query': query, 'wrong_title': title, 'sections': [s.model_dump() for s in response.sections]}


@pytest.mark.parametrize('query,title', NEAR_MISSES)
def test_hard_filename_purpose_near_miss(query, title):
    assert attachment_form_score(query, title) == 0


def test_hard_explicitly_excluded_family_form_is_not_recommended(tmp_path, monkeypatch):
    query = 'mẫu đơn xác nhận sinh viên không phải con thương binh'
    title = 'Đơn xác nhận SV là con thương binh, bệnh binh.docx'
    store, _, url = attachment_archive(tmp_path, title)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='FORM'))
    for ref in output.get('reference_links', []):
        sections = compact_reference_sections(ref, query)
        assert not any(url in section['items'] for section in sections
                       if section['title'] != 'Nguồn và giới hạn'), sections


def test_hard_excluded_form_is_not_returned_as_fallback_source(tmp_path, monkeypatch):
    query = 'mẫu đơn xác nhận sinh viên không phải con thương binh'
    store, version, url = attachment_archive(tmp_path, 'Đơn xác nhận SV là con thương binh, bệnh binh.docx')
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='FORM'))
    assert not any(ref['version_id'] == version for ref in output.get('reference_links', []))
    response = advisor._deterministic_response('review', 'review', [
        {'call_id': 'source', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output}])
    assert not any(url in s.items for s in response.sections)


def test_easy_transfer_major_article_link_remains_supported(tmp_path):
    query = 'mẫu đơn xin chuyển ngành'
    url = 'https://hnue.edu.vn/forms/chuyen-nganh.docx'
    text = 'Sinh viên muốn chuyển ngành dùng mẫu đơn xin chuyển ngành tại [Tải mẫu](' + url + ').'
    store, _ = article_archive(tmp_path, [('review-major', 'Hướng dẫn chuyển ngành', text)])
    refs = HybridRetriever(store).discover_source_links(query, search_intent='FORM')
    assert refs
    assert any(url in section['items'] for ref in refs
               for section in compact_reference_sections(ref, query))


def test_hard_transfer_major_does_not_match_specialized_exam(tmp_path):
    query = 'mẫu đơn xin chuyển ngành'
    url = 'http://daotao.hnue.edu.vn/Uploads/files/M2a-Hoan-thi-mon-chuyen-nganh.docx'
    text = 'Sinh viên làm đơn xin hoãn thi môn chuyên ngành theo [Mẫu 2a](' + url + ').'
    store, _ = article_archive(tmp_path, [('review-exam', 'Hoãn thi môn chuyên ngành', text)])
    refs = HybridRetriever(store).discover_source_links(query, search_intent='FORM')
    assert not any(url in section['items'] for ref in refs
                   for section in compact_reference_sections(ref, query))


@pytest.mark.parametrize('query,allowed', [
    ('mẫu đơn xin thôi học và mẫu đơn xin chuyển ngành', {'thôi học', 'chuyển ngành'}),
    ('mẫu đơn không phải thôi học mà nghỉ học tạm thời', {'nghỉ học tạm thời'}),
])
def test_hard_compound_or_negated_leave_query_stays_safe(tmp_path, query, allowed):
    """Clarification/no match is acceptable; an excluded form is not."""
    title = 'Mẫu đơn xin thôi học.docx'
    store, _, url = attachment_archive(tmp_path, title)
    for ref in HybridRetriever(store).discover_source_links(query, search_intent='FORM'):
        sections = compact_reference_sections(ref, query)
        if 'thôi học' not in allowed:
            assert not any(url in s['items'] for s in sections if s['title'] != 'Nguồn và giới hạn')


def test_hard_compound_leave_transfer_must_not_suggest_exam_forms(tmp_path, monkeypatch):
    query = 'mẫu đơn xin thôi học và mẫu đơn xin chuyển ngành'
    text = ('Sinh viên hoãn thi sẽ phải đăng kí dự thi ở kì thi tiếp theo và được tính điểm lần đầu. '
        'Chậm nhất 03 tuần trước kì thi tiếp theo, sinh viên làm đơn xin tham gia dự thi môn chuyên ngành '
        '(theo [Mẫu 2b](http://daotao.hnue.edu.vn/Uploads/files/M2b-Thi-bo-sung-mon-chuyen-nganh.docx)). '
        'Trong trường hợp bất khả kháng, không thể tham gia thi môn chuyên ngành, sinh viên làm đơn hoãn thi '
        'môn chuyên ngành (theo [Mẫu 2a](http://daotao.hnue.edu.vn/Uploads/files/M2a-Hoan-thi-mon-chuyen-nganh.docx)).')
    store, _ = article_archive(tmp_path, [('3171', 'Hoãn thi học phần và đăng kí dự thi ở kì thi tiếp theo', text)])
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='FORM'))
    response = advisor._deterministic_response('review', 'review', [
        {'call_id': 'source', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output}])
    assert not any('M2a-Hoan' in item or 'M2b-Thi' in item for s in response.sections for item in s.items), [s.model_dump() for s in response.sections]


def test_hard_real_paragraph_preserves_ordered_leave_purpose(tmp_path, monkeypatch):
    """Folded 'thời gian' and 'chuyên ngành' cannot imply 'thôi học/chuyển ngành'."""
    query = 'mẫu đơn xin thôi học và mẫu đơn xin chuyển ngành'
    text = '**II. Hoãn thi, đăng kí thi môn chuyên ngành**\n\nTrong trường hợp bất khả kháng, không thể tham gia thi môn chuyên ngành, sinh viên làm đơn hoãn thi môn chuyên ngành ([**theo Mẫu 2a**](http://daotao.hnue.edu.vn/Uploads/files/M2a-Hoan-thi-mon-chuyen-nganh.docx)) và gửi kèm minh chứng về\xa0*Văn phòng khoa*\xa0trước thời gian thi của môn thi.\n\nSinh viên hoãn thi sẽ phải\xa0**đăng kí dự thi ở kì thi tiếp\xa0theo**\xa0và được\xa0**tính điểm lần đầu**. Chậm nhất\xa0**03 tuần trước kì thi tiếp theo**, sinh viên làm đơn xin tham gia dự thi môn chuyên ngành mà sinh viên đã được hoãn thi ([**theo Mẫu 2b**](http://daotao.hnue.edu.vn/Uploads/files/M2b-Thi-bo-sung-mon-chuyen-nganh.docx)) và gửi về Văn phòng khoa.\n\n'
    store, _ = article_archive(tmp_path, [('3171', 'Hoãn thi học phần và đăng kí dự thi ở kì thi tiếp theo', text)])
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='FORM'))
    response = advisor._deterministic_response('review', 'review', [
        {'call_id': 'source', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output}])
    assert not any('M2a-Hoan' in item or 'M2b-Thi' in item for s in response.sections for item in s.items), [s.model_dump() for s in response.sections]


@pytest.mark.parametrize('query,title', [
    ('tôi muốn viết đơn xác nhận SV là con thương binh, bệnh binh thì biểu mẫu đâu', 'Đơn xác nhận SV là con thương binh, bệnh binh.docx'),
    ('mau don mien thi mon Tin hoc', 'Mẫu đơn xin Miễn học - Miễn Thi môn Tin học đại cương.docx'),
    ('mẫu đơn xin nghỉ học tạm thời', 'Mẫu đơn xin Nghỉ học tạm thời - Thôi học.docx'),
    ('mẫu đơn xin thôi học', 'Mẫu đơn xin Nghỉ học tạm thời - Thôi học.docx'),
    ('mẫu đơn xác nhận kết quả học tập', 'Mẫu đơn xin xác nhận kết quả học tập.docx'),
    ('mẫu đơn chuyển điểm sang chương trình 2', 'Mẫu đơn đề nghị chuyển điểm sang chương trình 2.docx'),
])
def test_easy_positive_filename_spellings(query, title):
    assert attachment_form_score(query, title) > 0


@pytest.mark.parametrize('change', ['spoof_host', 'userinfo', 'bad_port', 'metadata_title', 'metadata_url', 'revoked', 'superseded'])
def test_medium_provenance_rejects_forgery(tmp_path, change):
    query = 'mẫu đơn xin xác nhận kết quả học tập'
    store, _, _ = attachment_archive(tmp_path, 'Mẫu đơn xin xác nhận kết quả học tập.docx')
    ref = HybridRetriever(store).discover_source_links(query, search_intent='FORM')[0]
    assert trusted_source_reference(ref)
    if change == 'spoof_host': ref['source_url'] = 'https://drive.google.com.evil.example/form.docx'
    elif change == 'userinfo': ref['source_url'] = 'https://evil@drive.google.com/form.docx'
    elif change == 'bad_port': ref['source_url'] = 'https://drive.google.com:444/form.docx'
    elif change == 'metadata_title': ref['metadata']['title'] = 'Mẫu đơn khác'
    elif change == 'metadata_url': ref['metadata']['source_url'] = 'https://drive.google.com/file/d/swapped/view'
    elif change == 'revoked': ref['metadata']['revoked_at'] = '2026-10-01'
    else: ref['metadata']['superseded_by_version_id'] = 999
    assert not trusted_source_reference(ref)


@pytest.mark.parametrize('title', ['Mẫu đơn xin xác nhận kết quả học tập.docx',
    'Mẫu đơn xin Miễn học - Miễn Thi môn Tin học đại cương.docx',
    'Mẫu đơn đề nghị chuyển điểm sang chương trình 2.docx'])
def test_easy_exact_form_is_discoverable(tmp_path, title):
    query = title.removesuffix('.docx')
    store, version, url = attachment_archive(tmp_path, title)
    refs = HybridRetriever(store).discover_source_links(query, search_intent='FORM')
    matching = [ref for ref in refs if ref['version_id'] == version]
    assert matching
    assert compact_reference_sections(matching[0], query)[0]['items'] == [url]


@pytest.mark.parametrize('target,current,credits,remaining', [
    (2.83, 2.6, 75, 30), (3.2, 2.8, 64, 42), (3.99, 1.0, 90, 5), (0.0, 3.5, 6, 3),
])
def test_easy_gpa_goal_obeys_weighted_equation(target, current, credits, remaining):
    result = GPAService.plan(target, remaining, credits, current*credits)
    average = (target*(credits+remaining)-current*credits)/remaining
    if average > 4: assert result['status'] == 'INFEASIBLE'
    elif average <= 0: assert result['status'] == 'ALREADY_ACHIEVED'
    else: assert result['required_average'] == pytest.approx(average, abs=0.001)


@pytest.mark.asyncio
async def test_hard_account_boundary_rejects_cross_session_copy_mutation_and_trace():
    sid = 'review-boundary-' + uuid4().hex
    copied = 'review-copy-' + uuid4().hex
    async with api_client() as client:
        assert (await client.post('/api/advisor/sessions', json={'session_id': sid})).status_code == 200
        session_store.add_exchange(sid, 'Câu hỏi riêng giả lập', {'summary': 'Kết quả riêng giả lập'})
        other = await client.post('/api/auth/register', json={'username':'review_other', 'full_name':'Synthetic user',
            'email':'stu999999997@hnue.edu.vn','password':'review-password-456'})
        assert other.status_code == 201
        client.headers['Authorization'] = 'Bearer ' + other.json()['token']
        for method, url, payload in [
            ('GET',f'/api/advisor/sessions/{sid}',None),
            ('DELETE',f'/api/advisor/sessions/{sid}',None),
            ('POST','/api/advisor/sessions',{'session_id':copied,'copy_transcript_from':sid}),
            ('POST','/api/advisor/transcript/paste',{'session_id':sid,'text':'1\tEVIL101\tOther\t3\t\t8\t4\tA'}),
            ('POST','/api/advisor/chat',{'session_id':sid,'message':'GPA của tôi'}),
            ('POST','/api/advisor/actions/confirm',{'session_id':sid,'confirmation_token':'f'*32}),
        ]:
            response = await client.request(method, url, json=payload)
            if url in {'/api/advisor/transcript/paste', '/api/advisor/actions/confirm'}:
                assert response.status_code in {404, 405}
            elif url == '/api/advisor/sessions':
                assert response.status_code == 422  # Removed copy field is forbidden for every owner.
            else:
                assert response.status_code == 404, (method, url, response.status_code)
        assert 'transcript' not in session_store.state(sid)
        assert session_store.history(sid)[0]['content'] == 'Câu hỏi riêng giả lập'
    session_store.delete(sid)
    session_store.delete(copied)
