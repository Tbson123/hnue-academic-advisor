from copy import deepcopy

import pytest

from app.agents import advisor
from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
from tests.test_document_synthesis import trace


@pytest.mark.parametrize(('message', 'focused'), [
    ('Em cần mẫu C7, đừng lấy mẫu C8.', 'Đơn thực tập mẫu C7'),
    ('Cho em mẫu gửi phòng A, không phải phòng B.', 'Mẫu đăng ký gửi phòng A'),
    ('Em cần đơn nghỉ tạm thời, chưa muốn thôi học hẳn.', 'Đơn nghỉ học tạm thời bảo lưu kết quả'),
])
def test_focused_form_query_is_not_polluted_by_rejected_alternatives(message, focused):
    arguments = {'query': focused, 'cohort': 'K74'}
    plan = advisor.ExecutionPlan(steps=[advisor.PlanStep(id='form',
        tool='search_official_documents', arguments=arguments)])
    result = advisor._augment_execution_plan(message, plan)
    assert result.steps[0].arguments == arguments


def reviewed_form(status='PASS'):
    item = trace('Mẫu đăng ký sử dụng phòng học')
    ref = item['output']['reference_links'][0]
    ref['metadata']['reviewed_source'] = {
        'visual_review_status': status, 'preview_kind': 'FORM',
        'search_labels': ['Đơn đăng ký sử dụng phòng học. Kính gửi: Phòng A'],
        'purpose_labels': ['Đăng ký sử dụng phòng học'],
        'table_preview': {'preview_kind': 'FORM', 'images': [{'pdf_page': 1}]},
    }
    return item


def test_reviewed_form_metadata_can_support_recipient_without_mutating_ocr():
    item = reviewed_form()
    original = deepcopy(item)
    sources = collect_sources([item], 'Cho em mẫu đăng ký sử dụng phòng học')
    assert item == original
    assert sources[0]['text'] == original['output']['reference_links'][0]['excerpt']
    metadata = [p for p in sources[0]['paragraphs'] if p['id'].startswith('M')]
    assert metadata and 'Phòng A' in ' '.join(p['text'] for p in metadata)
    answer = DocumentAnswer(points=[{'question': 'Mẫu gửi phòng nào?',
        'content': 'Mẫu này gửi Phòng A.', 'source_id': 'S1',
        'paragraph_ids': [next(p['id'] for p in metadata if 'Phòng A' in p['text'])]}])
    assert 'Phòng A' in render_answer(answer, sources)[0].content
    answer.points[0].paragraph_ids = ['M999']
    with pytest.raises(ValueError, match='UNKNOWN_PARAGRAPH'):
        render_answer(answer, sources)
    answer.points[0].question = 'Mẫu ở trang nào?'
    answer.points[0].content = 'Ảnh mẫu ở trang 1.'
    answer.points[0].paragraph_ids = [next(p['id'] for p in metadata if 'trang ảnh' in p['text'])]
    assert 'trang 1' in render_answer(answer, sources)[0].content


def test_unreviewed_metadata_is_not_added_to_evidence():
    source = collect_sources([reviewed_form('PENDING')], 'mẫu đăng ký phòng học')[0]
    assert not any(p['id'].startswith('M') for p in source['paragraphs'])
