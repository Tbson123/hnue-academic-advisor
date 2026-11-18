"""Import source-bound fee/scholarship chunks into a NEW archive, retaining history."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from app.services.knowledge_chunking import source_links
from app.services.knowledge_store import KnowledgeStore, sha256_text, safe_http_url


def file_sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def import_fee_scholarship(store: KnowledgeStore, review: Path, assets: Path, *, corpus_name: str = 'fee-scholarship') -> dict:
    actor=corpus_name+'-import'
    chunker_version=corpus_name+'-v1'
    report=json.loads((review/'validation-report.json').read_text())
    if report['status']!='PASS':raise ValueError('Corpus chưa qua kiểm tra cấu trúc/ảnh')
    for name,digest in report['dataset_hashes'].items():
        if file_sha(review/name)!=digest:raise ValueError('Dữ liệu thay đổi sau review: '+name)
    units=json.loads((review/'units.json').read_text())
    chunks=json.loads((review/'text-chunks.json').read_text())+json.loads((review/'image-chunks.json').read_text())
    if len({c['chunk_id'] for c in chunks})!=len(chunks):raise ValueError('Trùng chunk ID')
    by_unit={u['id']:u for u in units}
    for unit in units:
        if file_sha(Path(unit['source_path']))!=unit['source_sha256']:raise ValueError('Nguồn thay đổi sau review')
        safe_http_url(unit['source_url'])
    for chunk in chunks:
        if chunk['document_id'] not in by_unit or not chunk['text'].strip() or len(chunk['text'])>12000:
            raise ValueError('Chunk thiếu nguồn/nội dung hoặc vượt giới hạn an toàn')
        for asset in chunk.get('assets',[]):
            path=Path(asset['image_path'])
            if file_sha(path)!=asset['image_sha256'] or path.read_bytes()[:8]!=b'\x89PNG\r\n\x1a\n':
                raise ValueError('Ảnh thay đổi sau review')
        if chunk.get('assets') and chunk['reviewed_source']['visual_review_status']!='PASS':
            raise ValueError('Ảnh chưa được đối chiếu')
    assets.mkdir(parents=True,exist_ok=True)
    artifacts=store.path.parent/'artifacts';artifacts.mkdir(exist_ok=True)
    copies=[]
    for unit in units:
        p=Path(unit['source_path']);copies.append((p,artifacts/(unit['source_sha256']+p.suffix),unit['source_sha256']))
        for alternative in unit.get('alternative_artifacts',[]):
            p=Path(alternative['path']);copies.append((p,artifacts/(alternative['sha256']+p.suffix),alternative['sha256']))
    for chunk in chunks:
        for a in chunk.get('assets',[]):copies.append((Path(a['image_path']),assets/(a['image_sha256']+'.png'),a['image_sha256']))
    for origin,target,digest in copies:
        if file_sha(origin)!=digest:raise ValueError('Artifact nguồn không khớp checksum')
        if target.exists():
            if file_sha(target)!=digest:raise ValueError('Không ghi đè artifact khác checksum')
        else:shutil.copyfile(origin,target)
    counts={'documents':0,'text_chunks':0,'image_chunks':0,'images':len({a['image_sha256'] for c in chunks for a in c.get('assets',[])})}
    with store.connection() as db:
        now=store._now()
        for unit in units:
            document_id=unit.get('reuse_document_id') or store._document_key(unit['kind'],unit['source_url'],unit['source_document_id'])
            original=db.execute('SELECT kind,canonical_source_url FROM knowledge_documents WHERE id=?',(document_id,)).fetchone()
            if original and (original['kind']!=unit['kind'] or original['canonical_source_url']!=unit['source_url']):
                raise ValueError('Không khớp định danh tài liệu gốc')
            if not original:db.execute('INSERT INTO knowledge_documents VALUES (?,?,?,?)',(document_id,unit['kind'],unit['source_url'],now))
            records=[c for c in chunks if c['document_id']==unit['id']]
            if not records:raise ValueError('Tài liệu không có chunk')
            markdown='';positions=[]
            for c in records:
                start=len(markdown);markdown+=c['text'];positions.append((start,len(markdown)));markdown+='\n\n'
            checksum=store._version_checksum(markdown,unit['source_sha256'])
            if db.execute('SELECT 1 FROM knowledge_document_versions WHERE document_id=? AND content_checksum=?',(document_id,checksum)).fetchone():
                raise ValueError('Version đã được import')
            artifact='artifacts/'+unit['source_sha256']+Path(unit['source_path']).suffix
            version=db.execute('''INSERT INTO knowledge_document_versions
                (document_id,source_document_id,title,source_url,source_article_ids,published_at,original_path,
                 markdown,content_checksum,source_checksum,conversion_status,conversion_warnings,original_artifact_path,imported_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,'EXTRACTED',?,?,?)''',
                (document_id,unit['source_document_id'],unit['title'],unit['source_url'],json.dumps(unit['source_article_ids']),unit['published_at'],
                 unit['source_path'],markdown,checksum,unit['source_sha256'],
                 'Text PARTIAL_VISUAL_QA; source image previews checked; current validity UNKNOWN. '+' '.join(unit['warnings']),artifact,now)).lastrowid
            db.execute('''INSERT INTO knowledge_metadata_revisions
                (version_id,verification_status,document_type,scope,form_url,note,actor,created_at,
                 issuing_authority,document_number,issued_on,evidence_json)
                VALUES (?,'NEEDS_REVIEW',NULL,'UNKNOWN',NULL,?,?,?,?,?,?,?)''',
                (version,'Source-bound text/images; current applicability not verified.',actor,now,unit['issuer'],unit['document_number'],unit['issued_on'],
                 json.dumps({'field_evidence':unit['field_evidence'],'source_scope':unit['source_scope'],'source_urls':unit['source_urls'],
                             'relations':unit['relations'],'alias_published_at':unit.get('alias_published_at',{})},ensure_ascii=False)))
            for old_id in unit['retire_version_ids']:
                row=db.execute('SELECT * FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1',(old_id,)).fetchone()
                if not row:raise ValueError('Version lịch sử không có metadata')
                revision=dict(row);revision.pop('id')
                revision.update(superseded_by_version_id=version,actor=actor,created_at=now,
                                note='Replaced source content/structure; historical chunks retained.')
                db.execute(f"INSERT INTO knowledge_metadata_revisions ({','.join(revision)}) VALUES ({','.join('?' for _ in revision)})",tuple(revision.values()))
            config=json.dumps({'source_sha256':unit['source_sha256'],'dataset_hashes':report['dataset_hashes']},sort_keys=True)
            generation=sha256_text(f'{chunker_version}\0{version}\0{config}')
            db.execute('INSERT INTO knowledge_semantic_generations VALUES (?,?,?,?,1,?)',(generation,version,chunker_version,config,now))
            for ordinal,(c,(start,end)) in enumerate(zip(records,positions)):
                parent=sha256_text(f'{generation}\0{c["chunk_id"]}\0PARENT')
                pages=[s['pdf_page'] for s in c['source_spans'] if s.get('pdf_page') is not None]
                extra={**c['reviewed_source'],'chunk_id':c['chunk_id'],'source_spans':c['source_spans'],
                       'source_unit_id':unit['id'],'source_scope':c['reviewed_source'].get('source_scope',unit['source_scope'])}
                for level in ['PARENT','CHILD']:
                    cid=parent if level=='PARENT' else sha256_text(f'{generation}\0{c["chunk_id"]}\0CHILD')
                    db.execute('INSERT INTO knowledge_chunks VALUES (?,?,?,?,?,?,?,?,?)',(cid,version,None if level=='PARENT' else parent,level,ordinal,
                               ' > '.join(c['heading_path']),min(pages) if pages else None,max(pages) if pages else None,c['text']))
                    db.execute('INSERT INTO knowledge_chunk_metadata VALUES (?,?,?,?,?,?,?,?,?)',(cid,generation,start,end,json.dumps(c['heading_path'],ensure_ascii=False),
                               c['content_kind'],json.dumps(source_links(c['text']),ensure_ascii=False),'[]',c['retrieval_text']))
                    db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)',(cid,json.dumps(extra,ensure_ascii=False)))
                    if level=='CHILD':db.execute('INSERT INTO knowledge_chunks_fts (chunk_id,text) VALUES (?,?)',(cid,c['retrieval_text']))
                counts['image_chunks' if c.get('assets') else 'text_chunks']+=1
            counts['documents']+=1
        # Preserve actual HNUE/official links and relational targets as source data.
        for unit in units:
            row=db.execute('SELECT id FROM knowledge_document_versions WHERE source_document_id=? ORDER BY id DESC LIMIT 1',(unit['source_document_id'],)).fetchone()
            for link in {x['url'] for c in chunks if c['document_id']==unit['id'] for x in source_links(c['text'])}:
                db.execute('INSERT OR IGNORE INTO knowledge_links (from_version_id,to_url,relation,label) VALUES (?, ?,\'SOURCE_LINK\',NULL)',(row['id'],link))
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ['source','output','review','assets']:parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--corpus-name',choices=['fee-scholarship','regulations'],default='fee-scholarship')
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().parent!=args.source.resolve().parent:
        raise SystemExit('Output phải là file mới cùng thư mục kho cũ')
    with sqlite3.connect(args.source.resolve().as_uri()+'?mode=ro',uri=True) as origin,sqlite3.connect(args.output) as target:origin.backup(target)
    print(json.dumps(import_fee_scholarship(KnowledgeStore(args.output),args.review,args.assets,corpus_name=args.corpus_name),ensure_ascii=False))

if __name__=='__main__':main()
