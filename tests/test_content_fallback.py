from copy import deepcopy
import json
from pathlib import Path

import pytest

from app.agents import advisor
from app.services.knowledge_answers import compact_reference_sections


def reference(text):
    return dict(title='Quy trình minh họa',source_url='https://dtdh.hnue.edu.vn/1013/123',
        excerpt=text,metadata=dict(kind='ARTICLE',retrieval_selection=dict(search_intent='CONTENT')))


def test_recorded_native_answer_does_not_lose_target_or_parent():
    trace=json.loads((Path(__file__).parent/'fixtures/content-fallback-native-search.json').read_text())
    before=deepcopy(trace)
    response=advisor._deterministic_response('public-fixture','request',[trace])
    text=' '.join(s.content for s in response.sections)
    assert 'Tiếng Anh 1 và Tiếng Anh 2 phải cùng một trình độ.' in text
    assert 'Tiếng Anh 1 ở trình độ A2 thì Tiếng Anh 2 bắt buộc ở trình độ A2.' in text
    assert '1. Đối với sinh viên toàn trường, trừ SV hệ K' in text
    assert 'SV hệ CLC bắt buộc phải học ngoại ngữ là Tiếng Anh.' in text
    assert response.status=='UNKNOWN' and response.missing_inputs
    assert trace==before


def test_content_preserves_all_conditions_instead_of_keyword_selection():
    parent='1. Chỉ áp dụng khi đã được xác nhận; không áp dụng tự động.'
    context='a) Thông tin đăng ký lựa chọn hồ sơ và quy trình. '+('Mô tả nguồn. '*65)
    target='b) Hồ sơ chỉ được chuyển tiếp khi có chữ ký; không chấp nhận bản thiếu xác nhận.'
    source=reference('\n\n'.join([parent,context,target]));before=deepcopy(source)
    content=compact_reference_sections(source,'Thông tin đăng ký lựa chọn hồ sơ và quy trình')[0]['content']
    assert content=='Trích đoạn từ nguồn đã lưu: '+' '.join([parent,context.strip(),target])
    assert source==before


@pytest.mark.parametrize('length',[5999,6000])
def test_content_bound_keeps_whole_text(length):
    text='x'*length
    assert compact_reference_sections(reference(text),'Nội dung?')[0]['content']=='Trích đoạn từ nguồn đã lưu: '+text


def test_oversized_context_is_not_replaced_with_one_short_favorable_clause():
    target='Có thể nộp hồ sơ.'
    text=target+'\n\n'+('Điều kiện bắt buộc; '*400)+'Không áp dụng tự động.'
    sections=compact_reference_sections(reference(text),'Có thể nộp hồ sơ?')
    assert 'quá dài' in sections[0]['content']
    assert target not in sections[0]['content']
    assert sections[-1]['items']==['https://dtdh.hnue.edu.vn/1013/123']


def test_legacy_short_snippet_budget_is_unchanged():
    source=reference('Điều kiện bắt buộc; '*60)
    source['metadata']['retrieval_selection']={}
    assert 'quá dài' in compact_reference_sections(source,'Điều kiện?')[0]['content']
