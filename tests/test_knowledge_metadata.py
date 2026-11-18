import json

import pytest

from app.agents import academic_tools
from app.services.knowledge_metadata import extract_candidates, metadata_for_chunk, structural_metadata
from tests.test_source_discovery import source_store
from tests.test_rag_chat import settings


TEXT = '''# Quy định
Đơn vị ban hành: Trường Đại học Sư phạm Hà Nội
Số hiệu: 123/QĐ
Loại văn bản: Quyết định
Ngày ban hành: 01/09/2026
Có hiệu lực từ ngày: 15/09/2026
Phạm vi áp dụng: sinh viên chính quy
Chương trình đào tạo: CNTT
Khóa: K73
## Điều 1. Điều kiện
Nội dung chưa được rà soát.
'''


def prepared(tmp_path):
    store = source_store(tmp_path)
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET markdown=?,content_checksum='fixture-v2'", (TEXT,))
    store.extract_metadata()
    return store


def test_candidates_keep_quotes_and_do_not_infer_from_publication():
    fields = extract_candidates(TEXT)['fields']
    assert fields['document_year'][0]['value'] == 2026
    assert fields['scope_text'][0]['value'] == 'sinh viên chính quy'
    for candidates in fields.values():
        for item in candidates:
            assert TEXT[item['start']:item['end']] == item['quote']
    assert not extract_candidates('# Học bổng 2026\nNgày cập nhật nguồn: 2026-09-01')['fields']
    conflicting = extract_candidates('Ngày ban hành: 01/01/2024\nNgày ban hành: 01/01/2025')
    assert len(conflicting['fields']['document_year']) == 2


def test_extraction_idempotent_without_promotion(tmp_path):
    store = prepared(tmp_path)
    assert store.extract_metadata() == 0
    version = store.version(1)
    assert version['verification_status'] == 'NEEDS_REVIEW'
    assert version['document_year'] is None
    assert version['effective_from'] is None
    with store.read_connection() as db:
        payload = json.loads(db.execute('SELECT payload_json FROM knowledge_metadata_extractions ORDER BY id DESC LIMIT 1').fetchone()[0])
    assert payload['fields']['document_year'][0]['value'] == 2026


def review(store, details):
    return store.review_metadata(1, verification_status='NEEDS_REVIEW', document_type=None,
                                 note='Reviewed explicit label only, applicability unknown', actor='test', details=details)


def test_review_audit_preservation_and_clearing(tmp_path):
    store = prepared(tmp_path)
    first = review(store, {'document_year': 2026, 'issuing_authority': 'Trường Đại học Sư phạm Hà Nội',
                          'evidence': {'document_year': 'Ngày ban hành: 01/09/2026',
                                       'issuing_authority': 'Đơn vị ban hành: Trường Đại học Sư phạm Hà Nội'}})
    review(store, None)
    assert store.version(1)['document_year'] == 2026
    review(store, {'document_year': None})
    assert store.version(1)['document_year'] is None
    assert 'document_year' not in store.version(1)['review_evidence']
    with store.read_connection() as db:
        assert db.execute('SELECT document_year FROM knowledge_metadata_revisions WHERE id=?', (first,)).fetchone()[0] == 2026


@pytest.mark.parametrize('details', [
    {'document_year': 2026},
    {'document_year': True, 'evidence': {'document_year': 'Ngày ban hành: 01/09/2026'}},
    {'issuing_authority': 'Invented', 'evidence': {'issuing_authority': 'Absent quote'}},
    {'issuing_authority': 'Invented', 'evidence': {'issuing_authority': 'Đơn vị ban hành: Trường Đại học Sư phạm Hà Nội'}},
    {'verification_status': 'VERIFIED'},
    {'issued_on': '2026-02-30', 'evidence': {'issued_on': 'Ngày ban hành: 01/09/2026'}},
])
def test_bad_details_rejected_without_new_revision(tmp_path, details):
    store = prepared(tmp_path)
    before = store.version(1)['metadata_revision_id']
    with pytest.raises(ValueError):
        review(store, details)
    assert store.version(1)['metadata_revision_id'] == before


def test_metadata_in_tool_and_read_only_compatibility(tmp_path, monkeypatch):
    store = prepared(tmp_path)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query='học bổng'))
    metadata = output['reference_links'][0]['metadata']
    assert metadata['verification_status'] == 'NEEDS_REVIEW'
    assert metadata['extraction']['status'] == 'NEEDS_REVIEW'
    assert metadata['document_year'] is None
    assert metadata['page_start'] == 2
    with store.connection() as db:
        db.execute('DROP TABLE knowledge_metadata_extractions')
        for name in ('issuing_authority', 'document_year', 'document_number', 'issued_on', 'evidence_json'):
            db.execute(f'ALTER TABLE knowledge_metadata_revisions DROP COLUMN {name}')
    with store.read_connection() as db:
        chunk = db.execute('SELECT id FROM knowledge_chunks LIMIT 1').fetchone()[0]
        assert metadata_for_chunk(db, 1, chunk)['extraction'] is None
    # Schema upgrades are explicit writer operations and repeat safely.
    store.extract_metadata()
    assert store.extract_metadata() == 0


def test_structural_labels_not_prose_references():
    result = structural_metadata('## Chương II. Quy định\n### Điều 3. Điều kiện\nMục 2. Hồ sơ\nXem Điều 9 để biết thêm.')
    assert result['articles'] == ['Điều 3. Điều kiện']
    assert result['chapters'] == ['Chương II. Quy định']
    assert result['items'] == ['Mục 2. Hồ sơ']
