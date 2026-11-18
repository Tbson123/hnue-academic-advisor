from copy import deepcopy
import json
from pathlib import Path

import pytest

from app.services.document_synthesis import DocumentAnswer, collect_sources, render_answer
from tests.test_document_synthesis import trace


def answer(content, paragraph_ids=None):
    return DocumentAnswer(points=[dict(question='Quy định được hỏi', content=content,
        source_id='S1', paragraph_ids=paragraph_ids or ['P1'])])


@pytest.mark.parametrize('source,content,expected', [
    ('Chọn 01 trong 02 lựa chọn.', 'Chọn 1 trong 2 lựa chọn.', 'Chọn 01 trong 02 lựa chọn.'),
    ('Có 1 lựa chọn.', 'Có 01 lựa chọn.', 'Có 1 lựa chọn.'),
    ('Kết quả là 000.', 'Kết quả là 0.', 'Kết quả là 000.'),
    ('Mã hồ sơ: 0012345.', 'Mã hồ sơ: 12345.', 'Mã hồ sơ: 0012345.'),
    ('Số lượng là 01.', 'Số lượng là 1.', 'Số lượng là 01.'),
    ('Có 01 và 1 lựa chọn.', 'Có 1 lựa chọn.', 'Có 1 lựa chọn.'),
])
def test_restore_exact_unambiguous_source_integer_spelling_without_mutating_evidence(source, content, expected):
    sources = collect_sources([trace(source)], 'Quy định?')
    draft = answer(content)
    original_sources, original_draft = deepcopy(sources), draft.model_dump()
    sections = render_answer(draft, sources)
    assert sections[0].content == 'Theo nguồn đã lưu: ' + expected
    assert sources == original_sources and draft.model_dump() == original_draft


@pytest.mark.parametrize('source,content', [
    ('Có 15 lựa chọn.', 'Có 16 lựa chọn.'),
    ('Có 01 hoặc 02 lựa chọn.', 'Có 3 lựa chọn.'),
    ('Mã A01.', 'Mã A1.'),
    ('Có 01 lựa chọn.', 'Mã A1.'),
    ('Mã A01.', 'Có 1 lựa chọn.'),
    ('Mã DEFE0105.', 'Mã DEFE105.'),
    ('Có 01 hoặc 001 lựa chọn.', 'Có 1 lựa chọn.'),
    ('Mức 03.50.', 'Mức 3.50.'),
    ('Mức 03,50.', 'Mức 3,50.'),
    ('Mức 01.', 'Mức 1.0.'),
    ('Mức 01.', 'Mức .1.'),
    ('Mức 05%.', 'Mức 5%.'),
    ('Mức 05 %.', 'Mức 5 %.'),
    ('Mức 1.000.', 'Mức 1000.'),
    ('Mức -01.', 'Mức 1.'),
    ('Mức - 01.', 'Mức 1.'),
    ('Mức −01.', 'Mức 1.'),
    ('Mức + 01.', 'Mức 1.'),
    ('Giá trị 01/02.', 'Giá trị 1/2.'),
    ('Thời điểm 01:02.', 'Thời điểm 1:2.'),
    ('Thời điểm 09: 02.', 'Có 2 lựa chọn.'),
    ('Thời điểm 09:02.', 'Có 2 lựa chọn.'),
    ('Mã 01-02.', 'Mã 1-2.'),
    ('Biểu thức 02 * 03.', 'Biểu thức 2 * 3.'),
])
def test_number_restoration_cannot_invent_values_repair_attached_identifiers_or_guess_formats(source, content):
    sources = collect_sources([trace(source)], 'Quy định?')
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(answer(content), sources)


def test_only_cited_paragraphs_can_supply_number_spelling():
    sources = collect_sources([trace('Quy định chung.\n\nCó 01 lựa chọn.')], 'Quy định?')
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(answer('Có 1 lựa chọn.'), sources)
    draft = answer('Có 1 lựa chọn.', ['P2'])
    assert 'Có 01 lựa chọn.' in render_answer(draft, sources)[0].content


def test_additional_cited_source_can_supply_exact_spelling():
    other = trace('Có 01 lựa chọn.')
    other['output']['reference_links'][0].update(version_id=2, chunk_id='other')
    sources = collect_sources([trace('Quy định chung.'), other], 'Quy định?')
    draft = answer('Có 1 lựa chọn.')
    draft.points[0].additional_sources = [dict(source_id='S2', paragraph_ids=['P1'])]
    draft = DocumentAnswer.model_validate(draft.model_dump())
    assert 'Có 01 lựa chọn.' in render_answer(draft, sources)[0].content


def test_actual_foreign_language_claim_keeps_the_source_counts():
    # Public, frozen native output; this is a regression, not a business answer map.
    fixture = json.loads((Path(__file__).parent / 'fixtures/document_number_spelling_e07.json').read_text())
    sources = [fixture['source']]
    rendered = render_answer(DocumentAnswer(points=[fixture['point']]), sources)
    assert 'tự chọn 01 trong 02 ngoại ngữ' in rendered[0].content
    assert sources[0]['source_url'] in rendered[-1].items


def test_restored_spelling_cannot_expand_the_existing_answer_budget():
    sources = collect_sources([trace('Số lượng là ' + '0' * 1500 + '.')], 'Quy định?')
    draft = answer('Số lượng là 0.')
    with pytest.raises(ValueError):
        render_answer(draft, sources)
    assert draft.points[0].content == 'Số lượng là 0.'
