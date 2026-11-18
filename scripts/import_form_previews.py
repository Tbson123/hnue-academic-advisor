"""Append one atomic image-backed chunk per reviewed local form file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import unicodedata

from app.services.knowledge_chunking import source_links
from app.services.knowledge_store import KnowledgeStore, sha256_text


def file_sha(path: Path) -> str:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def import_form_previews(store: KnowledgeStore, manifest: Path, assets: Path) -> dict:
    records = json.loads(manifest.read_text())
    if len({r['chunk_id'] for r in records}) != len(records):
        raise ValueError('Mỗi tệp phải có một chunk riêng')
    originals = []
    with store.read_connection() as db:
        for record in records:
            if not record['atomic'] or record['visual_review_status'] != 'PASS':
                raise ValueError('Biểu mẫu chưa được review ảnh')
            if file_sha(Path(record['path'])) != record['source_sha256']:
                raise ValueError('Tệp nguồn thay đổi sau review')
            matches = record['archive_matches']
            original = db.execute('SELECT * FROM knowledge_document_versions WHERE id=?', (matches[0]['id'],)).fetchone()
            if (not original or unicodedata.normalize('NFC',Path(original['title']).name) != record['filename']
                    or original['source_url'] != matches[0]['source_url']):
                raise ValueError('Không khớp nguồn biểu mẫu đã lưu')
            if record['provenance_match'] == 'SOURCE_SHA256' and original['source_checksum'] != record['source_sha256']:
                raise ValueError('Checksum nguồn không khớp')
            if record['provenance_match'] == 'FILENAME_LOCAL_REVISION' and not record['warnings']:
                raise ValueError('Bản local khác nguồn phải ghi rõ giới hạn')
            pages = [a['pdf_page'] for a in record['assets']]
            if pages != [p for p in range(1, record['page_count'] + 1) if p not in record['omitted_blank_pages']]:
                raise ValueError('Ảnh thiếu trang hoặc sai thứ tự')
            if not pages or not record['content'].strip():
                raise ValueError('Chunk không có nội dung/ảnh')
            for asset in record['assets']:
                path = Path(asset['image_path'])
                if file_sha(path) != asset['image_sha256'] or path.read_bytes()[:8] != b'\x89PNG\r\n\x1a\n':
                    raise ValueError('Ảnh thay đổi sau review')
            originals.append(dict(original))
    assets.mkdir(parents=True, exist_ok=True)
    artifact_dir = store.path.parent / 'artifacts'; artifact_dir.mkdir(exist_ok=True)
    for record in records:
        files = [(Path(record['path']), artifact_dir / (record['source_sha256'] + Path(record['path']).suffix), record['source_sha256'])]
        files.extend((Path(a['image_path']), assets / (a['image_sha256'] + '.png'), a['image_sha256']) for a in record['assets'])
        for origin, target, digest in files:
            if target.exists():
                if file_sha(target) != digest: raise ValueError('Không ghi đè artifact sai checksum')
            else: shutil.copyfile(origin, target)
    with store.connection() as db:
        for record, original in zip(records, originals):
            markdown = record['content']; now = store._now()
            checksum = store._version_checksum(markdown, record['source_sha256'])
            if db.execute('SELECT 1 FROM knowledge_document_versions WHERE document_id=? AND content_checksum=?',
                          (original['document_id'], checksum)).fetchone():
                raise ValueError('Bản biểu mẫu này đã import')
            artifact = 'artifacts/' + record['source_sha256'] + Path(record['path']).suffix
            version = db.execute('''INSERT INTO knowledge_document_versions
                (document_id,source_document_id,title,source_url,source_article_ids,published_at,original_path,
                 markdown,content_checksum,source_checksum,conversion_status,conversion_warnings,original_artifact_path,imported_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,'EXTRACTED',?,?,?)''',
                (original['document_id'],original['source_document_id'],record['filename'],original['source_url'],
                 original['source_article_ids'],original['published_at'],record['relative_path'],markdown,checksum,
                 record['source_sha256'],'; '.join(record['warnings']),artifact,now)).lastrowid
            db.execute('''INSERT INTO knowledge_metadata_revisions
                (version_id,verification_status,document_type,scope,form_url,note,actor,created_at,evidence_json)
                VALUES (?,'NEEDS_REVIEW',?,'UNKNOWN',?,?, 'form-preview-import',?,?)''',
                (version,'PROCEDURE' if record['preview_kind']=='PROCEDURE' else 'FORM',
                 original['source_url'],'Source file preview; current validity unverified.',now,
                 json.dumps({'source_sha256':record['source_sha256'],'provenance_match':record['provenance_match']},ensure_ascii=False)))
            for match in record['archive_matches']:
                revision = dict(db.execute('SELECT * FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1', (match['id'],)).fetchone())
                revision.pop('id');revision.update(superseded_by_version_id=version,actor='form-preview-import',created_at=now,
                    note='Replaced by atomic local file preview; historical source retained.')
                db.execute(f"INSERT INTO knowledge_metadata_revisions ({','.join(revision)}) VALUES ({','.join('?' for _ in revision)})",tuple(revision.values()))
            config = json.dumps({'source_sha256':record['source_sha256'],'manifest_sha256':file_sha(manifest)},sort_keys=True)
            generation = sha256_text(f'form-preview-v1\0{version}\0{config}')
            db.execute('INSERT INTO knowledge_semantic_generations VALUES (?,?,?,?,1,?)',(generation,version,'form-preview-v1',config,now))
            parent = sha256_text(f'{generation}\0PARENT')
            extra = {key:record[key] for key in ('chunk_id','filename','relative_path','source_sha256','form_titles','purpose_labels',
                     'preview_kind','warnings','page_count','omitted_blank_pages','provenance_match','visual_review_status','search_labels')}
            extra['table_preview'] = {'table_id':record['chunk_id'],'title':Path(record['filename']).stem,
                'preview_kind':record['preview_kind'],'warnings':record['warnings'],'images':[
                    {key:a[key] for key in ('pdf_page','role')} | {'url':f"/api/knowledge/assets/{a['image_sha256']}.png"} for a in record['assets']]}
            if record.get('search_label_evidence'):
                extra['search_label_evidence'] = record['search_label_evidence']
            extra['source_spans'] = [{'pdf_page':a['pdf_page'],'bbox_pixels':a['bbox_pixels'],'image_sha256':a['image_sha256']} for a in record['assets']]
            for level in ('PARENT','CHILD'):
                chunk_id = parent if level=='PARENT' else sha256_text(f'{generation}\0CHILD')
                db.execute('INSERT INTO knowledge_chunks VALUES (?,?,?,?,?,?,?,?,?)',
                    (chunk_id,version,None if level=='PARENT' else parent,level,0,record['filename'],1,record['page_count'],markdown))
                db.execute('INSERT INTO knowledge_chunk_metadata VALUES (?,?,?,?,?,?,?,?,?)',
                    (chunk_id,generation,0,len(markdown),json.dumps([record['filename'],*record['form_titles']],ensure_ascii=False),
                     'source_file_images',json.dumps(source_links(markdown),ensure_ascii=False),'[]',record['retrieval_text']))
                db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)',(chunk_id,json.dumps(extra,ensure_ascii=False)))
                if level=='CHILD': db.execute('INSERT INTO knowledge_chunks_fts (chunk_id,text) VALUES (?,?)',(chunk_id,record['retrieval_text']))
    return {'files':len(records),'atomic_chunks':len(records),'images':sum(len(r['assets']) for r in records),
            'verification_status':'NEEDS_REVIEW'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('source','output','manifest','assets'): parser.add_argument('--'+option,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().parent != args.source.resolve().parent:
        raise SystemExit('Output phải là file mới cùng thư mục kho cũ')
    with sqlite3.connect(args.source.resolve().as_uri()+'?mode=ro',uri=True) as source, sqlite3.connect(args.output) as target:
        source.backup(target)
    print(json.dumps(import_form_previews(KnowledgeStore(args.output),args.manifest,args.assets),ensure_ascii=False))
