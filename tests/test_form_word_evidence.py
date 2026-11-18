"""Original Word evidence remains available after removing the editor."""
import io
import zipfile
from hashlib import sha256

import pytest

from app.services.form_layout import W, with_native_word


def test_native_word_evidence_keeps_source_order_and_requires_matching_hash(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        archive.writestr('word/document.xml', f'<w:document xmlns:w="{W}"><w:body>'
            '<w:p><w:r><w:t>ĐƠN THỬ NGHIỆM</w:t></w:r></w:p><w:p/>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Nội dung trong bảng</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:p><w:r><w:t>Điều kiện nguồn.</w:t></w:r></w:p></w:body></w:document>')
    source = buf.getvalue()
    digest = sha256(source).hexdigest()
    path = tmp_path/f'{digest}.docx'
    path.write_bytes(source)
    metadata = {'reviewed_source': {'source_sha256': digest, 'visual_review_status': 'PASS', 'preview_kind': 'FORM'}}
    enriched = with_native_word(metadata, tmp_path)
    assert 'native_word' not in metadata['reviewed_source']
    assert enriched['reviewed_source']['native_word'] == dict(source_sha256=digest, method='OOXML', paragraphs=[
        dict(id=0, text='ĐƠN THỬ NGHIỆM'), dict(id=2, text='Nội dung trong bảng'), dict(id=3, text='Điều kiện nguồn.')])
    path.write_bytes(b'changed')
    assert with_native_word(metadata, tmp_path) == metadata


def test_question_numbers_are_not_asserted_source_facts():
    from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
    from tests.test_document_synthesis import trace
    item = trace('Đơn thực tập mẫu C7')
    item['output']['reference_links'][0]['title'] = 'Mẫu C7'
    sources = collect_sources([item], 'Cho em mẫu C7, không lấy C8')
    answer = DocumentAnswer(points=[dict(question='Mẫu C7, không dùng C8?', content='Đây là mẫu C7.',
        source_id='S1', paragraph_ids=['P1'])])
    assert render_answer(answer, sources)
    answer.points[0].content = 'Đây là mẫu C8.'
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(answer, sources)
