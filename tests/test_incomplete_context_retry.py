from copy import deepcopy
from types import SimpleNamespace

import pytest

from app.agents import academic_tools as at, advisor
from app.agents.session_store import session_store
from tests.test_document_repair import point, synthesis_app
from tests.test_document_synthesis import trace


@pytest.mark.parametrize('retry,requested,expected', [(False,8,5),(True,8,8),(True,3,3),(True,12,12)])
def test_only_private_retry_can_spend_the_requested_larger_source_budget(monkeypatch,tmp_path,retry,requested,expected):
    seen = {}
    class Retriever:
        def __init__(self,store): pass
        def resolve_source_urls(self,urls): return urls,[]
        def discover_source_links(self,query,**kwargs):
            seen.update(kwargs)
            return []
    monkeypatch.setattr(at,'knowledge_store_from_settings',lambda _:object())
    monkeypatch.setattr(at,'get_settings',lambda:SimpleNamespace())
    monkeypatch.setattr(at,'_retrieve_official_documents',lambda *a,**k:('SPARSE_RERANK',[],[]))
    monkeypatch.setattr(at,'HybridRetriever',Retriever)
    data = at.OfficialDocumentSearchInput(query='Quy trình hồ sơ thử nghiệm',top_k=requested,
        program='Test',cohort='K99',source_urls=['https://example.edu/rules'])
    at.search_official_documents(SimpleNamespace(document_retry=retry),data)
    assert seen['top_k'] == expected
    assert seen['program'] == 'Test' and seen['cohort'] == 'K99'
    assert seen['source_urls'] == data.source_urls


@pytest.mark.parametrize('different_scope,already_complete',[(False,False),(True,False),(False,True)])
@pytest.mark.asyncio
async def test_multiple_content_queries_retry_only_when_incomplete_and_scopes_agree(synthesis_app,monkeypatch,different_scope,already_complete):
    run,calls,_ = synthesis_app
    import langchain_google_genai as sdk
    original = sdk.ChatGoogleGenerativeAI
    first_args = dict(query='Điều kiện hồ sơ thử',program='Scope A',search_intent='CONTENT')
    second_args = dict(query='Thủ tục hồ sơ thử',program='Scope B' if different_scope else 'Scope A',search_intent='CONTENT')
    class Model(original):
        def with_structured_output(self,schema,**kwargs):
            if schema.__name__ != 'ExecutionPlanProposal':
                return super().with_structured_output(schema,**kwargs)
            class Invoker:
                async def ainvoke(self,messages):
                    return dict(intent='SOURCE_CONTENT',steps=[dict(id='policy',tool='search_official_documents',arguments=first_args),
                        dict(id='procedure',tool='search_official_documents',arguments=second_args)])
            return Invoker()
    monkeypatch.setattr(sdk,'ChatGoogleGenerativeAI',Model)
    searches = []
    def invoke(**kwargs):
        searches.append(dict(arguments=deepcopy(kwargs['arguments']),document_retry=kwargs.get('document_retry',False)))
        retry = kwargs.get('document_retry',False)
        item = trace('Hồ sơ được xử lý trong 15 ngày.')
        if retry:
            item['output']['reference_links'][0].update(chunk_id='additional-source')
        item.update(call_id=kwargs['call_id'],request_id=kwargs['request_id'],arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'],item)
        return item['output'],item
    monkeypatch.setattr(advisor,'execute_tool',invoke)
    draft = {'points':[point()]} if already_complete else {'unanswered':['Thời hạn xử lý']}
    response = await run(draft,{'points':[point()]},message='Điều kiện, thủ tục và thời hạn xử lý hồ sơ thử?')
    graphs = [t['output'] for t in response.tool_calls if t['name']=='__document_rag_graph__']
    assert graphs,(response.status,response.summary,[(t['name'],t.get('error'),str(t.get('output'))[:180]) for t in response.tool_calls],len(searches))
    graph = graphs[0]
    retry = not different_scope and not already_complete
    assert len(searches) == (3 if retry else 2)
    assert graph['retries'] == int(retry)
    if retry:
        assert searches[-1]['document_retry'] is True
        assert searches[-1]['arguments']['program'] == 'Scope A'
        assert searches[-1]['arguments']['query'] == 'Điều kiện, thủ tục và thời hạn xử lý hồ sơ thử?'
        assert any('15 ngày' in s.content for s in response.sections)
    elif different_scope:
        assert graph['status'] == 'RETRY_DISABLED'
