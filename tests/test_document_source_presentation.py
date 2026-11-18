from copy import deepcopy

from app.agents import advisor
from app.services.document_synthesis import DocumentAnswer, collect_sources, render_answer
from app.services.knowledge_answers import compact_reference_sections
from tests.test_document_synthesis import trace


def test_source_dates_are_distinct_and_do_not_certify_current_validity():
    ref = trace()['output']['reference_links'][0]
    ref.update(published_at='2024-05-06T12:00:00', metadata={
        'kind': 'ARTICLE', 'issued_on': '2024-04-02',
        'effective_from': '2024-05-01', 'verification_status': 'NEEDS_REVIEW'})
    before = deepcopy(ref)
    section = compact_reference_sections(ref, 'Nộp hồ sơ ở đâu?')[-1]
    assert section['title'] == 'Nguồn tài liệu'
    assert 'Ban hành: 02/04/2024' in section['content']
    assert 'Hiệu lực từ: 01/05/2024' in section['content']
    assert 'Cập nhật: 06/05/2024' in section['content']
    assert 'chưa xác định' not in section['content']
    assert 'chưa xác minh' not in section['content']
    assert 'còn hiệu lực' not in section['content']
    assert ref == before


def test_same_document_has_one_footer_with_all_specific_warnings_and_evidence():
    first = trace()
    second = deepcopy(first)
    second['call_id'] = 'docs-2'
    second['output']['reference_links'][0]['chunk_id'] = 'section-2'
    for item, warning in [(first, 'Tệp đính kèm chưa tải được: HTTP 523.'),
                          (second, 'Bản local khác checksum bản Drive.')]:
        item['output']['reference_links'][0]['metadata']['reviewed_source'] = {'warnings': [warning]}
    before = deepcopy([first, second])
    sources = collect_sources([first, second], 'Nộp hồ sơ ở đâu?')
    draft = DocumentAnswer(points=[{'question': 'Nộp hồ sơ ở đâu?',
        'content': 'Nộp tại Văn phòng khoa; không được miễn tự động.',
        'source_id': source['id'], 'paragraph_ids': ['P1']} for source in sources],
        unanswered=['Thời gian xử lý bao lâu?'])
    sections = render_answer(draft, sources)
    notes = [s for s in sections if s.title == 'Nguồn tài liệu']
    assert len(notes) == 1
    assert notes[0].items == [sources[0]['source_url']]
    assert sum(s.items.count(sources[0]['source_url']) for s in sections) == 1
    assert notes[0].content.count('Hồ sơ miễn học phí') == 1
    assert '523' in notes[0].content and 'checksum' in notes[0].content
    assert notes[0].evidence_tool_call_ids == ['docs', 'docs-2']
    assert any(s.title == 'Phần chưa đủ căn cứ' for s in sections)
    assert not any(s.title == 'Nguồn và giới hạn' for s in sections)
    assert [first, second] == before


def test_fallback_also_groups_duplicate_source_notes_without_changing_status():
    first = trace()
    second = deepcopy(first)
    second['call_id'] = 'docs-2'
    response = advisor._deterministic_response('qa', 'request', [first, second])
    notes = [s for s in response.sections if s.title == 'Nguồn tài liệu']
    assert len(notes) == 1
    assert notes[0].items == [first['output']['reference_links'][0]['source_url']]
    assert response.status != 'OK'
    assert response.missing_inputs
