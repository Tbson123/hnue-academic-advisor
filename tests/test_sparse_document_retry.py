from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents import academic_tools as at, advisor
from app.agents.session_store import session_store
from app.agents.tools import execute_tool
from tests.test_document_repair import point, synthesis_app
from tests.test_document_synthesis import trace
from tests.test_rag_chat import db_session


def test_model_cannot_select_private_retry_flag():
    from pydantic import ValidationError
    assert 'document_retry' not in at.OfficialDocumentSearchInput.model_json_schema()['properties']
    with pytest.raises(ValidationError):
        at.OfficialDocumentSearchInput(query='Hỏi quy trình',document_retry=True)


def test_private_retry_only_runs_document_search():
    sid='private-retry-'+uuid4().hex
    try:
        with db_session()as db:
            for name in('restore_transcript_revision','get_academic_status'):
                result,_=execute_tool(name=name,arguments={},session_id=sid,db=db,
                    request_id='test-private-retry',llm_only=True,document_retry=True)
                assert result['status']=='UNSUPPORTED'
                assert not result.get('confirmation_token')
    finally:session_store.delete(sid)


def test_sparse_retry_keeps_scope_budget_and_never_loads_dense(monkeypatch):
    seen={};scorer=object()
    class Retriever:
        def __init__(self,store):pass
        def hybrid(self,query,embedder=None,reranker=None,**filters):
            seen.update(query=query,embedder=embedder,reranker=reranker,filters=filters)
            return [{'chunk_id':'prepared'}]
    config=SimpleNamespace(knowledge_retrieval_mode='hybrid',knowledge_embedding_model_path='dense',
        knowledge_reranker_model_path='reranker')
    monkeypatch.setattr(at,'get_settings',lambda:config)
    monkeypatch.setattr(at,'HybridRetriever',Retriever)
    monkeypatch.setattr(at,'_local_reranker',lambda _:scorer)
    monkeypatch.setattr(at,'_local_embedder',lambda *a,**k:pytest.fail('Sparse retry loaded dense'))
    data=at.OfficialDocumentSearchInput(query='Hỏi quy trình đang lưu',program='Test',cohort='K99',
        document_types=['POLICY'],effective_on='2026-10-16',source_urls=['https://dtdh.hnue.edu.vn/1013/123'])
    mode,rows,warnings=at._retrieve_official_documents(object(),data,review=True,sparse_retry=True)
    assert mode=='SPARSE_RERANK' and rows==[{'chunk_id':'prepared'}] and warnings==[]
    assert seen['embedder'] is None and seen['reranker'] is scorer
    assert seen['filters']==dict(review=True,top_k=40,document_types=['POLICY'],program='Test',cohort='K99',
        effective_on='2026-10-16',source_urls=data.source_urls,reranker_top_k=32,search_intent='CONTENT')


@pytest.mark.asyncio
async def test_same_query_can_retry_with_a_different_strategy_and_preserve_selected_url(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;invocations=[]
    url='https://dtdh.hnue.edu.vn/1014/123'
    query=f'Thời hạn xử lý hồ sơ trong {url}'
    def invoke(**kwargs):
        invocations.append(deepcopy(kwargs['arguments'])|{'document_retry':kwargs.get('document_retry',False)})
        evidence=trace('Hồ sơ được xử lý trong 15 ngày.')
        if kwargs.get('document_retry'):
            evidence['output']['reference_links'][0]['chunk_id']='new-source'
        evidence.update(call_id=kwargs['call_id'],request_id=kwargs['request_id'],arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'],evidence)
        return evidence['output'],evidence
    monkeypatch.setattr(advisor,'execute_tool',invoke)
    response=await run({'unanswered':['Thời hạn xử lý']},{'points':[point()]},message=query,
        route={'intent':'BUSINESS','search_requests':[{'query':query,'search_intent':'CONTENT'}],
            'source_urls':[url],'presentation':'TEXT'})
    assert invocations, (response.status,response.summary,[(t['name'],t.get('error'))for t in response.tool_calls])
    assert len(invocations)==2 and not invocations[0]['document_retry'] and invocations[1]['document_retry']
    assert all(c['query']==query and c['source_urls']==[url] for c in invocations)
    assert any('15 ngày'in s.content for s in response.sections)
    graph=next(t['output']for t in response.tool_calls if t['name']=='__document_rag_graph__')
    assert graph['status']=='SUFFICIENT' and graph['retries']==1
