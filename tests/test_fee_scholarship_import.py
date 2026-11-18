import hashlib,json
from pathlib import Path
import pytest
from app.services.knowledge_store import KnowledgeStore
from scripts.import_fee_scholarship import import_fee_scholarship
from tests.test_knowledge_retrieval import ready

@pytest.fixture
def corpus(tmp_path):
    store=ready(tmp_path)
    source=tmp_path/'source.pdf';source.write_bytes(b'%PDF-1.4 public fixture')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    with store.read_connection() as db:
        original=dict(db.execute('SELECT * FROM knowledge_document_versions WHERE id=1').fetchone())
        document=dict(db.execute('SELECT * FROM knowledge_documents WHERE id=?',(original['document_id'],)).fetchone())
    review=tmp_path/'review';review.mkdir()
    unit={'id':'test-doc','kind':document['kind'],'title':'Mức học phí theo nguồn','source_path':str(source),'source_sha256':digest,
          'source_url':document['canonical_source_url'],'source_document_id':'test-source','source_article_ids':['123'],
          'source_urls':[document['canonical_source_url']],'published_at':None,'issuer':'Nguồn thử','document_number':None,'issued_on':None,
          'warnings':[],'field_evidence':[],'source_scope':{'cohort':'K74'},'relations':[],'retire_version_ids':[1],
          'reuse_document_id':original['document_id']}
    image=review/'table.png';image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
    image_sha=hashlib.sha256(image.read_bytes()).hexdigest()
    preview={'table_id':'joined','title':'Bảng hai trang','images':[{'pdf_page':p,'role':'TABLE_AND_CAPTION','url':'/api/knowledge/assets/'+image_sha+'.png'} for p in [4,5]]}
    common={'document_id':'test-doc','source_spans':[{'pdf_page':4},{'pdf_page':5}],'heading_path':['Nguồn thử','Bảng hai trang']}
    table={**common,'chunk_id':'joined','content_kind':'source_table_images','text':'Bảng hai trang; các cột được giữ bằng ảnh.',
           'retrieval_text':'Bảng học phí hai trang','reviewed_source':{'atomic':True,'visual_review_status':'PASS','table_preview':preview},
           'assets':[{'image_path':str(image),'image_sha256':image_sha,'pdf_page':p} for p in [4,5]]}
    text={**common,'chunk_id':'prose','content_kind':'source_prose','text':'Chỉ áp dụng cho phạm vi ghi trong nguồn. Không xác nhận giá hiện tại.',
          'retrieval_text':'học phí trong nguồn','reviewed_source':{'source_scope':{'cohort':'K74'},'text_verification_status':'PARTIAL_VISUAL_QA'}}
    for name,value in [('units.json',[unit]),('text-chunks.json',[text]),('image-chunks.json',[table])]:
        (review/name).write_text(json.dumps(value,ensure_ascii=False))
    report={'status':'PASS','dataset_hashes':{name:hashlib.sha256((review/name).read_bytes()).hexdigest() for name in ['units.json','text-chunks.json','image-chunks.json']}}
    (review/'validation-report.json').write_text(json.dumps(report))
    return store,review,tmp_path/'assets',image_sha


def test_import_keeps_history_offsets_unknown_validity_and_all_table_parts(corpus):
    store,review,assets,_=corpus
    with store.read_connection() as db:before=[tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks ORDER BY id')]
    result=import_fee_scholarship(store,review,assets)
    assert result=={'documents':1,'text_chunks':1,'image_chunks':1,'images':1}
    with store.read_connection() as db:
        assert before==[tuple(r) for r in db.execute('SELECT * FROM knowledge_chunks WHERE version_id=1 ORDER BY id')]
        for row in db.execute('SELECT c.text,v.markdown,a.char_start,a.char_end FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id WHERE c.version_id=2'):
            assert row['markdown'][row['char_start']:row['char_end']]==row['text']
        metadata=db.execute('SELECT * FROM knowledge_metadata_revisions WHERE version_id=2 ORDER BY id DESC LIMIT 1').fetchone()
        assert metadata['verification_status']=='NEEDS_REVIEW' and metadata['scope']=='UNKNOWN' and metadata['effective_from'] is None
        assert metadata['cohort'] is None
        payloads=[json.loads(r[0]) for r in db.execute('SELECT r.source_json FROM knowledge_reviewed_chunks r JOIN knowledge_chunks c ON c.id=r.chunk_id WHERE c.level=\'CHILD\'')]
        joined=next(p for p in payloads if p['chunk_id']=='joined')
        assert [i['pdf_page'] for i in joined['table_preview']['images']]==[4,5]
        assert db.execute('SELECT superseded_by_version_id FROM knowledge_metadata_revisions WHERE version_id=1 ORDER BY id DESC LIMIT 1').fetchone()[0]==2
        assert db.execute('PRAGMA foreign_key_check').fetchall()==[]


def test_changed_dataset_never_imports(corpus):
    store,review,assets,_=corpus
    (review/'text-chunks.json').write_text('[]')
    with pytest.raises(ValueError,match='thay đổi sau review'):import_fee_scholarship(store,review,assets)
    with store.read_connection() as db:assert db.execute('SELECT COUNT(*) FROM knowledge_document_versions').fetchone()[0]==1


def test_changed_source_never_imports(corpus):
    store,review,assets,_=corpus
    unit=json.loads((review/'units.json').read_text())[0]
    Path(unit['source_path']).write_bytes(b'changed original')
    with pytest.raises(ValueError,match='Nguồn thay đổi'):import_fee_scholarship(store,review,assets)


def test_existing_corrupt_image_is_not_overwritten(corpus):
    store,review,assets,digest=corpus
    assets.mkdir();path=assets/(digest+'.png');path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Không ghi đè'):import_fee_scholarship(store,review,assets)
    assert path.read_bytes()==b'corrupt'
