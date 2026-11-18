import hashlib
import json
from pathlib import Path

import pytest

from app.agents import academic_tools, advisor
from app.services.knowledge_retrieval import HybridRetriever
from app.services.knowledge_navigation import attachment_reference_score
from scripts.import_form_previews import import_form_previews
from tests.test_form_discovery import form_archive, QUERY, TITLE
from tests.test_rag_chat import settings


@pytest.fixture
def preview_archive(tmp_path):
    store, version = form_archive(tmp_path)
    source=tmp_path/'source.docx';source.write_bytes(b'local form fixture')
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with store.connection() as db: db.execute('UPDATE knowledge_document_versions SET source_checksum=? WHERE id=?',(sha,version))
    image=tmp_path/'image.png';image.write_bytes(b'\x89PNG\r\n\x1a\nfixture')
    image_sha=hashlib.sha256(image.read_bytes()).hexdigest()
    record={'chunk_id':'forms:fixture','atomic':True,'visual_review_status':'PASS','path':str(source),
        'source_sha256':sha,'filename':TITLE,'relative_path':TITLE,'page_count':2,'omitted_blank_pages':[],
        'archive_matches':[{'id':version,'source_url':'https://drive.google.com/file/d/fixture-form/view'}],
        'provenance_match':'SOURCE_SHA256','preview_kind':'FORM','form_titles':['GIẤY XÁC NHẬN'],
        'purpose_labels':[],'search_labels':[],'warnings':[], 'content':TITLE+'\n\nGIẤY XÁC NHẬN',
        'retrieval_text':TITLE+'\nGIẤY XÁC NHẬN',
        'assets':[{'image_path':str(image),'image_sha256':image_sha,'pdf_page':page,'role':'TABLE_AND_CAPTION','bbox_pixels':[0,0,10,10]} for page in (1,2)]}
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps([record]))
    return store,manifest,tmp_path/'assets',record


def test_atomic_file_preview_preserves_pages_offsets_and_old_source(preview_archive,monkeypatch):
    store,manifest,assets,record=preview_archive
    result=import_form_previews(store,manifest,assets)
    assert result['atomic_chunks']==1 and result['images']==2
    with store.read_connection() as db:
        assert db.execute('SELECT COUNT(*) FROM knowledge_chunks WHERE version_id=?',(record['archive_matches'][0]['id'],)).fetchone()[0]>0
        rows=db.execute("SELECT c.level,c.text,v.markdown,a.char_start,a.char_end FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id JOIN knowledge_semantic_generations g ON g.id=a.generation_id WHERE g.chunker_version='form-preview-v1'").fetchall()
        assert [r['level'] for r in rows].count('CHILD')==1
        assert all(r['markdown'][r['char_start']:r['char_end']]==r['text'] for r in rows)
    monkeypatch.setattr(academic_tools,'get_settings',lambda:settings(store.path))
    output=academic_tools.search_official_documents(None,academic_tools.OfficialDocumentSearchInput(query=QUERY,search_intent='FORM'))
    evidence={'call_id':'files','name':'search_official_documents','arguments':{'query':QUERY},'output':output}
    assert not any(b.type=='source_table' for b in advisor._deterministic_response('preview','preview',[evidence]).presentation_blocks)
    # The renderer receives this flag only after semantic image review succeeds.
    output['reference_links'][0]['metadata']['retrieval_selection']['image_review_status']='SUPPORTED'
    response=advisor._deterministic_response('preview','preview',[evidence])
    block=next(b for b in response.presentation_blocks if b.type=='source_table')
    assert [i.pdf_page for i in block.images]==[1,2]
    assert block.status=='PARTIAL'



@pytest.mark.parametrize('preview_kind', ['FORM', 'FORM_WITH_INSTRUCTIONS'])
def test_selected_form_shows_images_without_explicit_form_request(preview_archive, monkeypatch, preview_kind):
    store, manifest, assets, record = preview_archive
    title = 'Mẫu đơn đề nghị chuyển điểm sang chương trình 2.docx'
    with store.connection() as db:
        db.execute('UPDATE knowledge_document_versions SET title=? WHERE id=?',
                   (title, record['archive_matches'][0]['id']))
    record.update(filename=title, relative_path=title, preview_kind=preview_kind,
                  content=title + '\n\nĐƠN ĐỀ NGHỊ CHUYỂN ĐIỂM SANG CHƯƠNG TRÌNH 2',
                  retrieval_text=title)
    manifest.write_text(json.dumps([record]))
    import_form_previews(store, manifest, assets)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    query = 'Em học hai chương trình, đã được miễn một số môn ở chương trình thứ nhất. Sang chương trình thứ hai có phải làm hồ sơ lại không?'
    output = academic_tools.search_official_documents(
        None, academic_tools.OfficialDocumentSearchInput(query=query))
    assert any(ref['title'] == title for ref in output['reference_links'])
    response = advisor._deterministic_response('preview', 'preview', [{
        'call_id': 'files', 'name': 'search_official_documents',
        'arguments': {'query': query}, 'output': output,
    }])
    assert any(record['archive_matches'][0]['source_url'] in section.items for section in response.sections)
    block = next(b for b in response.presentation_blocks if b.type == 'source_table')
    assert block.title == Path(title).stem
    assert [image.pdf_page for image in block.images] == [1, 2]
    assert block.source_url == record['archive_matches'][0]['source_url']
    assert block.status == 'PARTIAL'


def test_rendered_heading_and_identifier_find_nested_form(preview_archive):
    store,manifest,assets,record=preview_archive
    title='4. Đơn xin tự liên hệ TTSP C1.docx'
    with store.connection() as db: db.execute('UPDATE knowledge_document_versions SET title=? WHERE id=?',(title,record['archive_matches'][0]['id']))
    record.update(filename=title,relative_path='Đơn Thực tập Sư phạm/'+title,
        search_labels=['ĐƠN ĐỀ NGHỊ ĐƯỢC THỰC TẬP SƯ PHẠM THEO HÌNH THỨC TỰ LIÊN HỆ MẪU C1'],
        content=title+'\n\nĐƠN ĐỀ NGHỊ ĐƯỢC THỰC TẬP SƯ PHẠM THEO HÌNH THỨC TỰ LIÊN HỆ',retrieval_text=title)
    manifest.write_text(json.dumps([record]));import_form_previews(store,manifest,assets)
    refs=HybridRetriever(store).discover_source_links('Cho em mẫu đơn thực tập sư phạm tự liên hệ C1',search_intent='FORM')
    assert refs and refs[0]['title']==title
    assert not any(ref['title']==title for ref in HybridRetriever(store).discover_source_links('Cho em mẫu đơn thực tập sư phạm tự liên hệ C2',search_intent='FORM'))


def test_generic_form_heading_cannot_match_an_unrelated_purpose():
    reference={'title':'Mẫu đơn xin Xác nhận vay vốn ngân hàng.docx',
               'metadata':{'reviewed_source':{'search_labels':['GIẤY XÁC NHẬN']}}}
    assert not attachment_reference_score(QUERY,reference)


def test_identifier_in_source_heading_overrides_omitted_filename_identifier():
    reference={'title':'Mẫu đơn phúc khảo KTĐG xếp lớp CLC.docx',
               'metadata':{'reviewed_source':{'search_labels':['ĐƠN ĐỀ NGHỊ PHÚC KHẢO CÁC LỚP CHẤT LƯỢNG CAO K73']}}}
    assert attachment_reference_score('Mẫu đơn phúc khảo KTĐG xếp lớp CLC K73',reference)>0
    assert not attachment_reference_score('Mẫu đơn phúc khảo KTĐG xếp lớp CLC K74',reference)


def test_recipient_in_source_metadata_ranks_matching_room_form():
    base={'title':'Mẫu đơn đăng ký sử dụng phòng học.docx'}
    administration=base | {'metadata':{'reviewed_source':{'search_labels':['ĐƠN ĐĂNG KÝ SỬ DỤNG PHÒNG HỌC Kính gửi: Phòng Quản trị']}}}
    training=base | {'metadata':{'reviewed_source':{'search_labels':['ĐƠN ĐĂNG KÝ SỬ DỤNG PHÒNG HỌC Kính gửi: Phòng Đào tạo']}}}
    query='Mẫu đăng ký sử dụng phòng học gửi Phòng Quản trị'
    assert attachment_reference_score(query,administration)>attachment_reference_score(query,training)
    unrelated={'title':'Mẫu đơn xin Miễn học - Miễn Thi môn Tiếng Việt.docx',
               'metadata':{'reviewed_source':{'search_labels':['Kính gửi: Phòng Đào tạo, Trường Đại học Sư phạm Hà Nội']}}}
    assert not attachment_reference_score('Mẫu đăng ký sử dụng phòng học gửi Phòng Đào tạo',unrelated)


def test_procedure_stays_atomic_and_explains_image_kind(preview_archive,monkeypatch):
    store,manifest,assets,record=preview_archive
    title='Quy trình xét hưởng chế độ hỗ trợ 116.docx'
    with store.connection() as db:db.execute('UPDATE knowledge_document_versions SET title=? WHERE id=?',(title,record['archive_matches'][0]['id']))
    record.update(filename=title,preview_kind='PROCEDURE',content=title+'\n\nBước 1. Nộp hồ sơ.\n\nBước 2. Kiểm tra.\n\nBước 3. Trả kết quả.',retrieval_text='Quy trình hỗ trợ 116')
    manifest.write_text(json.dumps([record]));import_form_previews(store,manifest,assets)
    monkeypatch.setattr(academic_tools,'get_settings',lambda:settings(store.path))
    query='Quy trình xét hưởng chế độ hỗ trợ 116'
    output=academic_tools.search_official_documents(None,academic_tools.OfficialDocumentSearchInput(query=query))
    response=advisor._deterministic_response('procedure','procedure',[{'call_id':'files','name':'search_official_documents','arguments':{'query':query},'output':output}])
    block=next(b for b in response.presentation_blocks if b.type=='source_table')
    assert 'hướng dẫn' in block.description
    assert len(block.images)==2


@pytest.mark.parametrize('change',['page','source','image','review'])
def test_changed_or_incomplete_previews_rejected(preview_archive,change):
    store,manifest,assets,record=preview_archive
    if change=='page':record['assets']=record['assets'][:1]
    elif change=='source':Path(record['path']).write_bytes(b'changed')
    elif change=='image':Path(record['assets'][0]['image_path']).write_bytes(b'changed')
    else:record['visual_review_status']='PENDING'
    manifest.write_text(json.dumps([record]))
    with pytest.raises(ValueError):import_form_previews(store,manifest,assets)
    with store.read_connection() as db:assert not db.execute("SELECT 1 FROM knowledge_semantic_generations WHERE chunker_version='form-preview-v1'").fetchone()
