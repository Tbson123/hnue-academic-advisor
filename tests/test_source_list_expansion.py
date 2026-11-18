from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from app.services.knowledge_retrieval import HybridRetriever
from tests.test_knowledge_retrieval import ready


@pytest.fixture
def family(tmp_path, monkeypatch):
    store = ready(tmp_path)
    article = dict(TieuDe='Quy trình hỗ trợ', NoiDung='<p>1. Trường hợp cần xét:</p><p>a) Có giấy xác nhận.</p><p>b) Không tự động áp dụng.</p><p>2. Thủ tục tiếp theo.</p>')
    archive = json.dumps(article, ensure_ascii=False).encode()
    sha = hashlib.sha256(archive).hexdigest()
    path = tmp_path / 'artifacts' / (sha + '.json'); path.parent.mkdir(); path.write_bytes(archive)
    rows = []
    title = article['TieuDe']
    for cid, parent, path_labels, own, context, body in [
        ('root', None, [title], [], [], ''),
        ('lead', 'root', [title, 'Khoản 1'], ['unit:html-0'], [], '1. Trường hợp cần xét:'),
        ('a', 'lead', [title, 'Khoản 1', 'Điểm a'], ['unit:html-2'], ['unit:html-0'], '1. Trường hợp cần xét:\n\na) Có giấy xác nhận.'),
        ('b', 'lead', [title, 'Khoản 1', 'Điểm b'], ['unit:html-4'], ['unit:html-0'], '1. Trường hợp cần xét:\n\nb) Không tự động áp dụng.'),
    ]:
        meta = dict(node_id=cid, parent_node_id=parent, heading_path=path_labels, own_line_refs=own,
            context_line_refs=context, source_sha256=sha, source_unit_id='unit', footnotes=[], warnings=[])
        rows.append(dict(chunk_id=cid, version_id=1, section=' > '.join(path_labels),
            excerpt=' > '.join(path_labels)+'\n\n'+body, reviewed_source=meta, source_checksum=sha))
    with store.connection() as db:
        db.execute('DELETE FROM knowledge_chunks WHERE level=\'CHILD\'')
        db.execute('DELETE FROM knowledge_chunks')
        db.execute("UPDATE knowledge_documents SET kind='ARTICLE', canonical_source_url='https://dtdh.hnue.edu.vn/1013/99999'")
        db.execute("UPDATE knowledge_document_versions SET title=?,source_url='https://dtdh.hnue.edu.vn/1013/99999',source_checksum=?,original_artifact_path=?",(title,sha,'artifacts/'+path.name))
        for i,row in enumerate(rows):
            db.execute("INSERT INTO knowledge_chunks (id,version_id,level,ordinal,section,text) VALUES (?,1,'PARENT',?,?,?)",(row['chunk_id'],i,row['section'],row['excerpt']))
            db.execute('INSERT INTO knowledge_reviewed_chunks (chunk_id,source_json) VALUES (?,?)',(row['chunk_id'],json.dumps(row['reviewed_source'],ensure_ascii=False)))
    store.review_metadata(1,verification_status='NEEDS_REVIEW',document_type='POLICY',scope='GLOBAL',note='fixture',actor='test')
    monkeypatch.setattr('app.core.config.get_settings',lambda:SimpleNamespace(knowledge_rag_path=store.path))
    return store, rows, archive, path


def search(store, **kwargs):
    return HybridRetriever(store).discover_source_links('Giải thích điều kiện',candidates=[dict(chunk_id='lead',version_id=1)],**kwargs)


def test_actual_source_leadin_recovers_all_children_with_distinct_citations(family):
    store,rows,_,_=family
    refs=search(store)
    assert [r['chunk_id'] for r in refs]==['lead','a','b']
    assert refs[2]['excerpt']==rows[3]['excerpt'] and 'Không tự động' in refs[2]['excerpt']
    assert all(r['metadata']['verification_status']=='NEEDS_REVIEW' for r in refs)
    assert refs[1]['retrieval_scores']=={}
    assert refs[1]['metadata']['retrieval_selection']['semantic_parent_chunk_id']=='lead'


def test_no_partial_family_if_source_or_character_budget_is_insufficient(family):
    store,_,_,_=family
    assert [r['chunk_id'] for r in search(store,top_k=2)]==['lead']
    with store.connection() as db:
        db.execute("UPDATE knowledge_chunks SET text=text || ? WHERE id='b'",('x'*6100,))
    assert [r['chunk_id'] for r in search(store)]==['lead']


def test_navigation_and_image_requests_keep_existing_behavior(family):
    store,_,_,_=family
    refs=search(store,search_intent='PREVIEW')
    assert all(not r['metadata']['retrieval_selection'].get('semantic_parent_chunk_id') for r in refs)


def test_tampered_source_or_negation_never_expands(family):
    store,_,archive,path=family
    path.write_bytes(archive+b' ')
    assert [r['chunk_id'] for r in search(store)]==['lead']
    path.write_bytes(archive)
    with store.connection() as db:
        db.execute("UPDATE knowledge_chunks SET text=replace(text,'Không tự động','Tự động') WHERE id='b'")
    assert [r['chunk_id'] for r in search(store)]==['lead']


def test_missing_child_cannot_be_assumed_complete(family):
    store,_,_,_=family
    with store.connection() as db: db.execute("DELETE FROM knowledge_reviewed_chunks WHERE chunk_id='b'")
    assert [r['chunk_id'] for r in search(store)]==['lead']


def test_invalid_source_hierarchy_is_rejected(family):
    from app.services.knowledge_hierarchy import source_list_children
    _,rows,archive,_=family
    parent=rows[1]
    assert [r['chunk_id'] for r in source_list_children(parent,rows,archive)]==['a','b']
    for mutation in ['wrong_version','same_document_wrong_parent','cross_source','missing_ancestor','sibling_context','footnote','table','duplicated_node','cycle']:
        bad=deepcopy(rows)
        if mutation=='wrong_version': bad[2]['version_id']=2
        elif mutation=='same_document_wrong_parent': bad[2]['reviewed_source']['parent_node_id']='root'
        elif mutation=='cross_source': bad[2]['reviewed_source']['source_sha256']='other'
        elif mutation=='missing_ancestor': bad[1]['reviewed_source']['parent_node_id']='missing'
        elif mutation=='sibling_context': bad[2]['reviewed_source']['context_line_refs'].append('unit:html-4')
        elif mutation=='footnote': bad[2]['reviewed_source']['footnotes']=[dict(text='unreviewed restriction')]
        elif mutation=='table': bad[2]['reviewed_source']['table_preview']=dict(table_id='t1')
        elif mutation=='duplicated_node': bad.append(deepcopy(bad[2]))
        elif mutation=='cycle': bad[0]['reviewed_source']['parent_node_id']='lead'
        assert source_list_children(bad[1],bad,archive)==[],mutation


def test_inactive_generation_child_cannot_complete_a_family(family):
    store,rows,_,_=family
    with store.connection() as db:
        db.execute("INSERT INTO knowledge_semantic_generations VALUES ('active',1,'fixture','{}',1,'test')")
        db.execute("INSERT INTO knowledge_semantic_generations VALUES ('old',1,'fixture','{}',0,'test')")
        for row in rows:
            db.execute("INSERT INTO knowledge_chunk_metadata VALUES (?,?,0,1,'[]','prose','[]','[]',?)",
                (row['chunk_id'],'old' if row['chunk_id']=='b' else 'active',row['excerpt']))
    assert [r['chunk_id'] for r in search(store)]==['lead']


def test_child_scope_conflict_rejects_the_whole_expansion(family):
    store,_,_,_=family
    with store.connection() as db:
        meta=json.loads(db.execute("SELECT source_json FROM knowledge_reviewed_chunks WHERE chunk_id='b'").fetchone()[0])
        meta['source_scope']=dict(cohort='K70')
        db.execute("UPDATE knowledge_reviewed_chunks SET source_json=? WHERE chunk_id='b'",(json.dumps(meta),))
    refs=HybridRetriever(store).discover_source_links('Sinh viên K71 cần giải thích điều kiện',candidates=[dict(chunk_id='lead',version_id=1)])
    assert [r['chunk_id'] for r in refs]==['lead']


def test_revocation_and_program_filters_are_preserved(family):
    store,_,_,_=family
    store.review_metadata(1,verification_status='NEEDS_REVIEW',document_type='POLICY',scope='PROGRAM',program='IT',note='fixture',actor='test')
    assert search(store,program='CHEM')==[]
    store.review_metadata(1,verification_status='REVOKED',document_type='POLICY',scope='GLOBAL',note='fixture',actor='test')
    assert search(store)==[]


def test_structure_does_not_depend_on_a_question_or_known_node_id(family):
    from app.services.knowledge_hierarchy import source_list_children
    store,rows,archive,_=family
    refs=HybridRetriever(store).discover_source_links('Các nhóm trong tài liệu này khác nhau ra sao?',candidates=[dict(chunk_id='lead',version_id=1)])
    assert [r['chunk_id'] for r in refs]==['lead','a','b']
    changed=deepcopy(rows)
    for row in changed:
        row['chunk_id']='new-'+row['chunk_id']
        m=row['reviewed_source'];m['node_id']='new-'+m['node_id']
        if m['parent_node_id']:m['parent_node_id']='new-'+m['parent_node_id']
    assert [r['chunk_id'] for r in source_list_children(changed[1],changed,archive)]==['new-a','new-b']


def test_source_point_label_must_match_the_caption(family):
    from app.services.knowledge_hierarchy import source_list_children
    _,rows,archive,_=family
    rows[3]['reviewed_source']['heading_path'][-1]='Điểm a'
    rows[3]['excerpt']=rows[3]['excerpt'].replace('Điểm b','Điểm a')
    assert source_list_children(rows[1],rows,archive)==[]


def test_archive_paths_outside_checksum_directory_are_not_read(family):
    store,_,archive,path=family
    private=path.parent.parent/'outside.json';private.write_bytes(archive)
    with store.connection() as db:
        db.execute('UPDATE knowledge_document_versions SET original_artifact_path=?',(str(private),))
    assert [r['chunk_id'] for r in search(store)]==['lead']
