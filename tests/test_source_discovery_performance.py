from contextlib import contextmanager
import json

from app.services.knowledge_retrieval import HybridRetriever
from tests.test_form_discovery import form_archive, QUERY, URL
from tests.test_source_discovery import article_archive


def test_form_discovery_reuses_connection_without_skipping_archive_parents(tmp_path, monkeypatch):
    store, version = form_archive(tmp_path)
    with store.connection() as db:
        for ordinal in range(30):
            db.execute("""INSERT INTO knowledge_chunks
                (id,version_id,parent_chunk_id,level,ordinal,text,section,page_start,page_end)
                VALUES (?,?,NULL,'PARENT',?,?,'fixture',NULL,NULL)""",
                (f'fixture-parent-{ordinal}', version, ordinal + 100, 'GIẤY XÁC NHẬN'))
    original = store.read_connection
    connections = []
    origin_queries = []

    class Connection:
        def __init__(self, db):
            self.db = db

        def execute(self, sql, parameters=()):
            if "WHERE d.kind='ARTICLE' AND v.source_document_id=?" in sql:
                origin_queries.append(parameters)
            return self.db.execute(sql, parameters)

    @contextmanager
    def counted_connection():
        connections.append(1)
        with original() as db:
            yield Connection(db)

    monkeypatch.setattr(store, 'read_connection', counted_connection)
    refs = HybridRetriever(store).discover_source_links(QUERY, candidates=[], search_intent='FORM')
    assert len(refs) == 1 and refs[0]['source_url'] == URL
    assert refs[0]['metadata']['origin_article_urls'] == ['https://dtdh.hnue.edu.vn/1014/3168']
    assert refs[0]['metadata']['retrieval_selection']['candidate_parents'] >= 30
    # Opening/authenticating PostgreSQL connections must not grow with the archive.
    assert len(connections) <= 2
    assert len(origin_queries) == 1


def test_unrelated_attachments_do_not_trigger_full_metadata_reads(tmp_path, monkeypatch):
    from app.services import knowledge_metadata
    title = 'Tài liệu đính kèm.docx'
    store, versions = article_archive(tmp_path, [
        ('3168', 'Biểu mẫu', 'Kho biểu mẫu dành cho sinh viên.'),
        ('matching', title, 'GIẤY XÁC NHẬN'),
        *[(f'unrelated-{i}', f'Quy định học tập {i}', 'Nội dung học vụ.') for i in range(30)],
    ])
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_document_id='article-3168' WHERE title='Biểu mẫu'")
        db.execute("UPDATE knowledge_documents SET kind='ATTACHMENT' WHERE id!=(SELECT document_id FROM knowledge_document_versions WHERE title='Biểu mẫu')")
        db.execute("UPDATE knowledge_document_versions SET source_article_ids='[\"3168\"]'")
        parent = db.execute("SELECT id FROM knowledge_chunks WHERE version_id=? AND level='PARENT'",
                            (versions[title],)).fetchone()[0]
        db.execute('INSERT INTO knowledge_reviewed_chunks (chunk_id,source_json) VALUES (?,?)',
                   (parent, json.dumps({'search_labels': ['Đơn xác nhận SV là con thương binh, bệnh binh']})))
    reads = []
    original = knowledge_metadata.metadata_for_chunk

    def counted_metadata(db, version_id, chunk_id):
        reads.append(version_id)
        return original(db, version_id, chunk_id)

    monkeypatch.setattr(knowledge_metadata, 'metadata_for_chunk', counted_metadata)
    refs = HybridRetriever(store).discover_source_links(QUERY, candidates=[], search_intent='FORM')
    assert [ref['title'] for ref in refs] == [title]
    assert refs[0]['metadata']['reviewed_source']['search_labels']
    assert refs[0]['metadata']['origin_article_urls'] == ['https://dtdh.hnue.edu.vn/1014/3168']
    assert reads == [versions[title]]
