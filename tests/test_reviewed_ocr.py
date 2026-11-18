import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agents import academic_tools, advisor
from app.agents.presentation import build_presentation_blocks
from app.services.knowledge_retrieval import HybridRetriever
from scripts.import_reviewed_ocr import import_reviewed_ocr
from tests.test_knowledge_retrieval import ready


@pytest.fixture
def review_data(tmp_path):
    store = ready(tmp_path)
    pdf = tmp_path / 'source.pdf'; pdf.write_bytes(b'%PDF-1.4 fixture')
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_checksum=?,source_article_ids='[\"3169\"]' WHERE id=1", (digest,))
        now = store._now()
        db.execute("INSERT INTO knowledge_documents VALUES ('origin','ARTICLE','https://dtdh.hnue.edu.vn/1018/3169',?)", (now,))
        db.execute("""INSERT INTO knowledge_document_versions (document_id,source_document_id,title,source_url,
            markdown,content_checksum,conversion_status,imported_at) VALUES
            ('origin','article-3169','Văn bản','https://dtdh.hnue.edu.vn/1018/3169','','origin','EXTRACTED',?)""", (now,))
        db.execute("""INSERT INTO knowledge_metadata_revisions
            (version_id,verification_status,scope,note,actor,created_at) VALUES
            (2,'NEEDS_REVIEW','UNKNOWN','fixture','test',?)""", (now,))
    title = 'Kế hoạch đào tạo đại học chính quy năm học 2026-2027'
    review = tmp_path / 'review'; (review / 'documents').mkdir(parents=True)
    image = tmp_path / 'table.png'; image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
    image_sha = hashlib.sha256(image.read_bytes()).hexdigest()
    text = {'chunk_id': '02:body:text', 'node_id': '02:body', 'document_id': '02', 'parent_node_id': '02:root',
            'title': 'Điều 1', 'heading_path': [title, 'Điều 1'], 'text': 'Ban hành kế hoạch.',
            'ancestor_context': [], 'content_kind': 'source_prose', 'source_spans': [{'pdf_page': 1}]}
    node = {'node_id': '02:body', 'required_context_node_ids': ['02:condition']}
    condition = {'node_id': '02:condition', 'text': 'Chỉ áp dụng trong phạm vi ghi ở văn bản.', 'source_spans': [{'pdf_page': 1}]}
    table = {'chunk_id': '02:table:T1', 'table_id': '02-T1', 'document_id': '02', 'source_sha256': digest,
             'title': title, 'description': 'Các cột: Ngày; Học kỳ; Công việc đào tạo.', 'keywords': ['Ngày', 'Học kỳ'],
             'heading_path': [title], 'atomic': True, 'content_kind': 'source_table_images',
             'table_pdf_pages_in_reading_order': [4, 3, 2], 'source_spans': [{'pdf_page': p} for p in [4, 3, 2]],
             'ocr_index_text': 'CHỮ Ô BẢNG SAI KHÔNG ĐƯỢC DÙNG LÀM TRÍCH ĐOẠN',
             'assets': [{'image_path': str(image), 'image_sha256': image_sha, 'pdf_page': p, 'role': 'TABLE_AND_CAPTION'} for p in [4, 3, 2]]}
    doc = {'document': {'id': '02', 'source': {'path': str(pdf), 'sha256': digest},
                       'metadata': {'title': title, 'issuer': 'Trường Đại học Sư phạm Hà Nội',
                                    'document_number': 'fixture', 'issued_on': '2026-07-06'}}}
    files = {'text-chunks.json': [text], 'table-chunks.json': [table], 'hierarchy-nodes.json': [node, condition],
             'line-audit.json': [], 'documents/02.json': doc}
    for name, data in files.items(): (review / name).write_text(json.dumps(data, ensure_ascii=False))
    hashes = {name: hashlib.sha256((review / name).read_bytes()).hexdigest() for name in files if '/' not in name}
    (review / 'validation-report.json').write_text(json.dumps({'status': 'PASS', 'dataset_hashes': hashes}))
    return store, review, tmp_path / 'assets', image_sha


def test_import_preserves_old_chunks_and_offsets_and_condition(review_data):
    store, review, assets, _ = review_data
    with store.read_connection() as db:
        old = [tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks ORDER BY id')]
    counts = import_reviewed_ocr(store, review, assets)
    assert counts == {'documents': 1, 'text_chunks': 1, 'table_chunks': 1, 'images': 1}
    with store.read_connection() as db:
        assert old == [tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks WHERE version_id=1 ORDER BY id')]
        for row in db.execute('SELECT c.text,v.markdown,a.char_start,a.char_end FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id'):
            assert row['markdown'][row['char_start']:row['char_end']] == row['text']
        body = db.execute("SELECT text FROM knowledge_chunks WHERE text LIKE '%Ban hành kế hoạch.%' AND version_id=3").fetchone()[0]
        assert 'Chỉ áp dụng trong phạm vi' in body
        revision = db.execute('SELECT * FROM knowledge_metadata_revisions WHERE version_id=3').fetchone()
        assert revision['verification_status'] == 'NEEDS_REVIEW' and revision['scope'] == 'UNKNOWN'
        assert revision['effective_from'] is None


@pytest.mark.parametrize('pages', [[4, 3, 2], list(range(4, 27))])
def test_non_form_question_returns_all_table_parts_without_cell_ocr(review_data, monkeypatch, pages):
    table_file = review_data[1] / 'table-chunks.json'
    tables = json.loads(table_file.read_text())
    asset = tables[0]['assets'][0]
    tables[0]['assets'] = [asset | {'pdf_page': p} for p in pages]
    tables[0]['table_pdf_pages_in_reading_order'] = pages
    table_file.write_text(json.dumps(tables, ensure_ascii=False))
    report_file = review_data[1] / 'validation-report.json'
    report = json.loads(report_file.read_text())
    report['dataset_hashes']['table-chunks.json'] = hashlib.sha256(table_file.read_bytes()).hexdigest()
    report_file.write_text(json.dumps(report))
    store, review, assets, _ = review_data; import_reviewed_ocr(store, review, assets)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: SimpleNamespace(knowledge_rag_path=store.path, knowledge_retrieval_mode='lexical'))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(
        query='Cho tôi xem toàn bộ bảng kế hoạch đào tạo đại học chính quy năm học 2026-2027'))
    assert output['status'] == 'NEEDS_REVIEW'
    blocks = build_presentation_blocks([{'call_id': 'table-call', 'name': 'search_official_documents', 'output': output}])
    block = next(b for b in blocks if b.type == 'source_table')
    assert [i.pdf_page for i in block.images] == pages
    assert block.status == 'PARTIAL'
    assert all('CHỮ Ô BẢNG SAI' not in r['excerpt'] for r in output['reference_links'])
    assert all('CHỮ Ô BẢNG SAI' not in r['retrieval_text'] for r in HybridRetriever(store).lexical('kế hoạch đào tạo', review=True))
    response = advisor._deterministic_response('table-review-session', 'table-review-request', [{
        'call_id': 'table-call', 'name': 'search_official_documents',
        'arguments': {'query': 'Cho tôi xem toàn bộ bảng kế hoạch đào tạo đại học chính quy năm học 2026-2027'},
        'output': output,
    }])
    assert [i.pdf_page for b in response.presentation_blocks if b.type == 'source_table' for i in b.images] == pages


def test_failed_checks_or_changed_crops_never_import(review_data):
    store, review, assets, _ = review_data
    (review / 'text-chunks.json').write_text('[]')
    with pytest.raises(ValueError, match='Dữ liệu thay đổi'):
        import_reviewed_ocr(store, review, assets)
    with store.read_connection() as db:
        assert db.execute('SELECT COUNT(*) FROM knowledge_document_versions').fetchone()[0] == 2


def test_list_question_keeps_image_table_when_prose_has_numbered_entries(review_data):
    store, review, assets, _ = review_data
    chunk_file = review / 'text-chunks.json'; chunks = json.loads(chunk_file.read_text())
    chunks[0]['text'] = 'Danh sách công việc đào tạo:\n1. Công việc thứ nhất.\n2. Công việc thứ hai.'
    chunk_file.write_text(json.dumps(chunks, ensure_ascii=False))
    report_file = review / 'validation-report.json'; report = json.loads(report_file.read_text())
    report['dataset_hashes']['text-chunks.json'] = hashlib.sha256(chunk_file.read_bytes()).hexdigest()
    report_file.write_text(json.dumps(report))
    import_reviewed_ocr(store, review, assets)
    with store.read_connection() as db:
        rows = [dict(r) for r in db.execute("""SELECT c.id chunk_id,c.version_id,a.content_kind
            FROM knowledge_chunks c JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id
            WHERE c.level='CHILD' ORDER BY a.content_kind DESC""")]
    links = HybridRetriever(store).discover_source_links('Danh sách công việc đào tạo', candidates=rows)
    assert links[0]['metadata']['reviewed_source']['table_preview']['table_id'] == '02-T1'


def test_corrupt_existing_asset_is_not_overwritten(review_data):
    store, review, assets, digest = review_data
    assets.mkdir(); path = assets / f'{digest}.png'; path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='không ghi đè'):
        import_reviewed_ocr(store, review, assets)
    assert path.read_bytes() == b'corrupt'


def test_public_image_route_is_restricted_to_hashes(review_data, monkeypatch):
    from app.core import config
    from app.api.routes import knowledge_asset
    from fastapi import HTTPException
    store, review, assets, digest = review_data; import_reviewed_ocr(store, review, assets)
    monkeypatch.setattr(config, 'get_settings', lambda: SimpleNamespace(knowledge_asset_path=assets))
    response = knowledge_asset(digest)
    assert response.media_type == 'image/png' and response.path == assets / f'{digest}.png'
    assert hashlib.sha256(Path(response.path).read_bytes()).hexdigest() == digest
    for bad in ['env', 'a' * 64, '../env', digest + '/env']:
        with pytest.raises(HTTPException) as error: knowledge_asset(bad)
        assert error.value.status_code == 404
