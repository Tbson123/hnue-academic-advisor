import json
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_source_discovery import source_store


def fixture(tmp_path, kind='source_prose'):
    store=source_store(tmp_path)
    store.build_semantic_chunks(1,child_chars=200,overlap=20,parent_chars=600)
    with store.connection() as db:
        child=dict(db.execute("SELECT * FROM knowledge_chunks WHERE level='CHILD' ORDER BY ordinal DESC LIMIT 1").fetchone())
        db.execute('UPDATE knowledge_chunk_metadata SET content_kind=?,retrieval_text=? WHERE chunk_id=?',
                   [kind,'Own condition only',child['id']])
        db.execute('UPDATE knowledge_chunks SET text=? WHERE id=?',
                   ['Condition applies only to practice.\n\nStudent has certificate.',child['id']])
    row=dict(chunk_id=child['id'],parent_chunk_id=child['parent_chunk_id'],version_id=child['version_id'],
             excerpt='Condition applies only to practice.\n\nStudent has certificate.',retrieval_text='Own condition only')
    return store,row


class RecordingReranker:
    def score(self,query,texts):
        self.query,self.texts=query,texts
        return [0.1]*len(texts)


def run(store,rows,monkeypatch,**kwargs):
    retriever=HybridRetriever(store);model=RecordingReranker()
    monkeypatch.setattr(retriever,'lexical',lambda *a,**k:rows)
    result=retriever.hybrid('Explain the certificate',reranker=model,review=True,top_k=len(rows),**kwargs)
    return model,result


def test_prose_reranker_reads_source_context_instead_of_isolated_condition(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    model,result=run(store,[row],monkeypatch)
    assert model.texts==[row['excerpt']]
    assert result[0]['reranker_text']==row['excerpt']
    assert result[0]['retrieval_text']=='Own condition only'
    assert result[0]['parent_context']


def test_image_form_index_is_not_replaced_with_raw_cells(tmp_path,monkeypatch):
    for kind in ['source_table_images','source_file_images','source_image']:
        path=tmp_path/kind;path.mkdir();store,row=fixture(path,kind)
        model,result=run(store,[row],monkeypatch)
        assert model.texts==['Own condition only']
        assert result[0]['reranker_text']=='Own condition only'


def test_unknown_or_legacy_annotation_keeps_existing_input(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    with store.connection() as db:db.execute('DELETE FROM knowledge_chunk_metadata WHERE chunk_id=?',[row['chunk_id']])
    model,_=run(store,[row],monkeypatch)
    assert model.texts==['Own condition only']


def test_chunk_kind_of_other_version_cannot_select_source_input(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    row=dict(row,version_id=row['version_id']+100)
    model,_=run(store,[row],monkeypatch)
    assert model.texts==['Own condition only']


def test_unchanged_bm25_and_vector_rows_can_be_reused_without_mutation(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    before=json.loads(json.dumps(row));run(store,[row],monkeypatch)
    assert row==before


def test_no_model_call_keeps_retrieval_input_without_source_hydration(tmp_path,monkeypatch):
    store,row=fixture(tmp_path);retriever=HybridRetriever(store)
    monkeypatch.setattr(retriever,'lexical',lambda *a,**k:[row])
    result=retriever.hybrid('Explain',review=True,top_k=1)
    assert 'reranker_text' not in result[0]


def test_parent_sibling_text_is_not_appended_to_prose_input(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    with store.connection() as db:
        db.execute('UPDATE knowledge_chunks SET text=? WHERE id=?',
                   ['Unrelated sibling clause from broader parent.',row['parent_chunk_id']])
    model,result=run(store,[row],monkeypatch)
    assert model.texts==[row['excerpt']]
    assert 'Unrelated sibling' not in model.texts[0]
    assert result[0]['parent_context']=='Unrelated sibling clause from broader parent.'


def test_source_bound_text_keeps_negation_in_tail(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    row=dict(row,excerpt='Original context.\n\n'+'Same clause. '*200+'Not eligible for full exemption.')
    with store.connection() as db:
        db.execute('UPDATE knowledge_chunks SET text=? WHERE id=?',[row['excerpt'],row['chunk_id']])
    model,_=run(store,[row],monkeypatch)
    assert model.texts[0]==row['excerpt'] and model.texts[0].endswith('Not eligible for full exemption.')


def test_document_wide_footnotes_do_not_expand_into_each_reranker_input(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    with store.connection() as db:
        db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)',
                   [row['chunk_id'],json.dumps({'footnotes':[{'text':'Whole-document amendments'}]})])
    model,result=run(store,[row],monkeypatch)
    assert model.texts==['Own condition only']
    assert result[0]['excerpt']==row['excerpt']


def test_empty_footnote_metadata_keeps_prose_context(tmp_path,monkeypatch):
    store,row=fixture(tmp_path)
    with store.connection() as db:
        db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)',
                   [row['chunk_id'],json.dumps({'footnotes':[]})])
    model,_=run(store,[row],monkeypatch)
    assert model.texts==[row['excerpt']]
