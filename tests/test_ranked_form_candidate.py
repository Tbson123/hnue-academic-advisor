import json
import pytest

from app.services.knowledge_retrieval import HybridRetriever
from app.services.knowledge_navigation import attachment_reference_score
from scripts.import_form_previews import import_form_previews
from tests.test_form_previews import preview_archive


@pytest.mark.parametrize('kind,ranked,expected',[
    ('FORM',True,True),('FORM_WITH_INSTRUCTIONS',True,True),
    ('PROCEDURE',True,False),('FORM',False,False)])
def test_ranked_reviewed_form_survives_different_wording(preview_archive,kind,ranked,expected):
    store,manifest,assets,record=preview_archive
    title='Mẫu đơn xin mượn thiết bị thực hành.docx'
    query='Em cần giấy để được dùng bộ dụng cụ trong buổi học, gửi cho em bản điền thông tin nhé.'
    vid=record['archive_matches'][0]['id']
    with store.connection() as db:db.execute('UPDATE knowledge_document_versions SET title=? WHERE id=?',(title,vid))
    record.update(filename=title,relative_path=title,preview_kind=kind,
        form_titles=['ĐƠN XIN MƯỢN THIẾT BỊ'],content=title+'\n\nĐƠN XIN MƯỢN THIẾT BỊ THỰC HÀNH',retrieval_text=title)
    manifest.write_text(json.dumps([record]));import_form_previews(store,manifest,assets)
    with store.read_connection() as db:
        vid,child=db.execute("SELECT c.version_id,c.id FROM knowledge_chunks c JOIN knowledge_reviewed_chunks r ON r.chunk_id=c.id WHERE c.level='CHILD' AND "+store.active_chunk_sql(db,'c')).fetchone()
    assert attachment_reference_score(query,{'title':title,'metadata':{'reviewed_source':record}})==0
    candidates=[dict(chunk_id=child,version_id=vid)] if ranked else []
    rows=HybridRetriever(store).discover_source_links(query,search_intent='FORM',candidates=candidates)
    assert bool(rows) is expected
    if rows:
        assert rows[0]['version_id']==vid and rows[0]['metadata']['reviewed_source']['table_preview']['images']


def test_literal_form_path_is_unchanged_when_strict_match_exists(preview_archive):
    from tests.test_form_discovery import QUERY,TITLE
    store,manifest,assets,_=preview_archive;import_form_previews(store,manifest,assets)
    rows=HybridRetriever(store).discover_source_links(QUERY,search_intent='FORM',candidates=[])
    assert rows and rows[0]['title']==TITLE
