"""Append reviewed OCR chunks to a copy of the current archive; never verify policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from app.services.knowledge_chunking import source_links
from app.services.knowledge_store import KnowledgeStore, sha256_text


def file_sha(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def import_reviewed_ocr(store: KnowledgeStore, review: Path, assets: Path) -> dict:
    report = json.loads((review / 'validation-report.json').read_text())
    if report['status'] != 'PASS':
        raise ValueError('Dữ liệu review chưa qua kiểm tra cấu trúc')
    for name, digest in report['dataset_hashes'].items():
        if file_sha(review / name) != digest:
            raise ValueError(f'Dữ liệu thay đổi sau kiểm tra: {name}')
    chunks = json.loads((review / 'text-chunks.json').read_text())
    tables = json.loads((review / 'table-chunks.json').read_text())
    nodes = {n['node_id']: n for n in json.loads((review / 'hierarchy-nodes.json').read_text())}
    documents = [json.loads(path.read_text())['document'] for path in sorted((review / 'documents').glob('*.json'))]
    originals = {}; aliases = {}
    with store.read_connection() as db:
        for document in documents:
            source = document['source']
            if file_sha(Path(source['path'])) != source['sha256']:
                raise ValueError(f"PDF nguồn không khớp: {document['id']}")
            rows = db.execute("""SELECT v.*,m.document_type,m.form_url
                FROM knowledge_document_versions v JOIN knowledge_documents d ON d.id=v.document_id
                JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id) FROM knowledge_metadata_revisions WHERE version_id=v.id)
                WHERE d.kind='ATTACHMENT' AND v.source_checksum=?
                  AND v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)""",
                (source['sha256'],)).fetchall()
            if not rows:
                raise ValueError(f"Không khớp version nguồn đang dùng: {document['id']}")
            row = next((r for r in rows if r['title'] == source.get('filename')), rows[-1])
            originals[document['id']] = dict(row)
            aliases[document['id']] = [r['id'] for r in rows]
    asset_files = {}
    for table in tables:
        if table['document_id'] not in originals or table['source_sha256'] != originals[table['document_id']]['source_checksum']:
            raise ValueError('Bảng không khớp PDF nguồn')
        main_pages = [a['pdf_page'] for a in table['assets'] if a['role'] == 'TABLE_AND_CAPTION']
        if not table['atomic'] or main_pages != table['table_pdf_pages_in_reading_order']:
            raise ValueError('Bảng không nguyên khối hoặc sai thứ tự')
        for asset in table['assets']:
            path = Path(asset['image_path']); digest = asset['image_sha256']
            if file_sha(path) != digest or path.read_bytes()[:8] != b'\x89PNG\r\n\x1a\n':
                raise ValueError(f"Ảnh bảng không khớp: {table['table_id']}")
            asset_files[digest] = path
    assets.mkdir(parents=True, exist_ok=True)
    for digest, origin in asset_files.items():
        target = assets / f'{digest}.png'
        if target.exists():
            if file_sha(target) != digest:
                raise ValueError('Ảnh đã lưu sai checksum; không ghi đè')
        else:
            shutil.copyfile(origin, target)

    counts = {'documents': 0, 'text_chunks': 0, 'table_chunks': 0, 'images': len(asset_files)}
    with store.connection() as db:
        for document in documents:
            did = document['id']; original = originals[did]; records = []
            for chunk in [c for c in chunks if c['document_id'] == did]:
                node = nodes[chunk['node_id']]
                conditions = [nodes[key] for key in node.get('required_context_node_ids', [])]
                context = [c['text'] for c in chunk['ancestor_context'] if c['text']]
                context.extend(c['text'] for c in conditions if c['text'] not in context)
                body = '\n\n'.join([*context, chunk['text']])
                excerpt = ' > '.join(chunk['heading_path']) + '\n\n' + body
                extra = {**chunk, 'required_context': [
                    {'node_id': c['node_id'], 'text': c['text'], 'source_spans': c['source_spans']} for c in conditions]}
                records.append((chunk, excerpt, excerpt, extra))
            for table in [t for t in tables if t['document_id'] == did]:
                excerpt = table['title'] + '\n\n' + table['description']
                # Only reviewed captions/headers rank tables; OCR cell order is not a transcription.
                retrieval = '\n'.join([*table['heading_path'], table['description'], *table['keywords']])
                extra = {k: v for k, v in table.items() if k not in {'ocr_index_text', 'raw_profile_table'}}
                extra['table_preview'] = {'table_id': table['table_id'], 'title': table['title'], 'images': [
                    {'url': f"/api/knowledge/assets/{a['image_sha256']}.png", 'pdf_page': a['pdf_page'], 'role': a['role']}
                    for a in table['assets']]}
                records.append((table, excerpt, retrieval, extra))
            markdown = ''; positions = []
            for record, excerpt, retrieval, extra in records:
                start = len(markdown); markdown += excerpt; positions.append((start, len(markdown)))
                markdown += '\n\n'
            checksum = store._version_checksum(markdown, original['source_checksum'])
            existing = db.execute('SELECT id FROM knowledge_document_versions WHERE document_id=? AND content_checksum=?',
                                  (original['document_id'], checksum)).fetchone()
            if existing:
                raise ValueError('Bản OCR này đã được import; không tạo lại version')
            now = store._now(); metadata = document['metadata']
            version_id = db.execute("""INSERT INTO knowledge_document_versions
                (document_id,source_document_id,title,source_url,source_article_ids,published_at,original_path,
                 markdown,content_checksum,source_checksum,conversion_status,conversion_warnings,original_artifact_path,imported_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,'EXTRACTED',?,?,?)""",
                (original['document_id'], original['source_document_id'], metadata['title'], original['source_url'],
                 original['source_article_ids'], original['published_at'], original['original_path'], markdown, checksum,
                 original['source_checksum'], 'VietOCR v3: PARTIAL_VISUAL_QA; table cells use source images.',
                 original['original_artifact_path'], now)).lastrowid
            db.execute("""INSERT INTO knowledge_metadata_revisions
                (version_id,verification_status,document_type,scope,form_url,note,actor,created_at,
                 issuing_authority,document_number,issued_on,evidence_json)
                VALUES (?,'NEEDS_REVIEW',?,'UNKNOWN',?,'User enabled v3 for review; current validity remains UNKNOWN.',
                        'reviewed-ocr-import',?,?,?,?,?)""",
                (version_id, original['document_type'], original['form_url'], now, metadata['issuer'],
                 metadata['document_number'], metadata['issued_on'], json.dumps(document.get('field_evidence', []), ensure_ascii=False)))
            # Retire every active URL alias of these exact PDF bytes, retaining historical rows/citations.
            for old_version in aliases[did]:
                revision = dict(db.execute('SELECT * FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1',
                                           (old_version,)).fetchone())
                revision.pop('id')
                revision.update(superseded_by_version_id=version_id, actor='reviewed-ocr-import', created_at=now,
                                note='Replaced by reviewed OCR v3 of the same source PDF; validity remains unverified.')
                db.execute(f"INSERT INTO knowledge_metadata_revisions ({','.join(revision)}) VALUES ({','.join('?' for _ in revision)})",
                           tuple(revision.values()))
            config = json.dumps({'source_pdf_sha256': original['source_checksum'], 'dataset_hashes': report['dataset_hashes']}, sort_keys=True)
            generation = sha256_text(f'vietocr-reviewed-v3\0{version_id}\0{config}')
            db.execute('INSERT INTO knowledge_semantic_generations VALUES (?,?,?, ?,1,?)',
                       (generation, version_id, 'vietocr-reviewed-v3', config, now))
            for ordinal, ((record, excerpt, retrieval, extra), (start, end)) in enumerate(zip(records, positions)):
                parent_id = sha256_text(f'{generation}\0{record["chunk_id"]}\0PARENT')
                pages = [span['pdf_page'] for span in record['source_spans']]
                extra['text_verification_status'] = 'PARTIAL_VISUAL_QA'
                for level in ('PARENT', 'CHILD'):
                    key = parent_id if level == 'PARENT' else sha256_text(f'{generation}\0{record["chunk_id"]}\0CHILD')
                    db.execute('INSERT INTO knowledge_chunks VALUES (?,?,?,?,?,?,?,?,?)',
                               (key, version_id, None if level == 'PARENT' else parent_id, level, ordinal,
                                ' > '.join(record['heading_path']), min(pages), max(pages), excerpt))
                    db.execute('INSERT INTO knowledge_chunk_metadata VALUES (?,?,?,?,?,?,?,?,?)',
                               (key, generation, start, end, json.dumps(record['heading_path'], ensure_ascii=False),
                                record['content_kind'], json.dumps(source_links(excerpt), ensure_ascii=False), '[]', retrieval))
                    db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)', (key, json.dumps(extra, ensure_ascii=False)))
                    if level == 'CHILD':
                        db.execute('INSERT INTO knowledge_chunks_fts (chunk_id,text) VALUES (?,?)', (key, retrieval))
                counts['table_chunks' if record['content_kind'] == 'source_table_images' else 'text_chunks'] += 1
            counts['documents'] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != args.source.resolve().parent:
        raise SystemExit('Output phải là file mới, cùng thư mục kho cũ để giữ đường dẫn artifact')
    with sqlite3.connect(args.source.resolve().as_uri() + '?mode=ro', uri=True) as source, sqlite3.connect(args.output) as target:
        source.backup(target)
    result = import_reviewed_ocr(KnowledgeStore(args.output), args.review, args.assets)
    print(json.dumps(result | {'archive': str(args.output), 'verification_status': 'NEEDS_REVIEW'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
