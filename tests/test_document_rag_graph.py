import asyncio
from copy import deepcopy
from time import perf_counter

import pytest

from app.services.document_rag_graph import run_document_rag
from app.services.document_synthesis import DocumentAnswer, collect_sources
from tests.test_document_synthesis import trace


def sources(cid='old'):
    evidence=trace('The source has a condition.')
    evidence['output']['reference_links'][0]['chunk_id']=cid
    return collect_sources([evidence],'Explain the condition')


def answer(s):
    return DocumentAnswer(points=[dict(question='Condition',content='The source has a condition.',source_id=s[0]['id'],paragraph_ids=['P1'])])


def run(initial, compose, retrieve, **kwargs):
    now=perf_counter()
    return run_document_rag(initial,compose,retrieve,allow_retry=kwargs.get('allow_retry',True),deadline=now+5,retrieval_deadline=kwargs.get('retrieval_deadline',now+4))


@pytest.mark.asyncio
async def test_sufficient_context_does_not_search_again():
    count=0
    async def compose(s):return answer(s)
    async def retrieve():
        nonlocal count
        count+=1
        return sources('new')
    result=await run(sources(),compose,retrieve)
    assert result['decision']=='SUFFICIENT' and count==0 and result['retries']==0
    assert result['events']==['compose','assess:SUFFICIENT']


@pytest.mark.asyncio
async def test_missing_context_searches_once_then_recomposes():
    seen=[]
    async def compose(s):
        seen.append(s[0]['chunk_id'])
        return answer(s) if s[0]['chunk_id']=='new' else DocumentAnswer(unanswered=['Condition?'])
    async def retrieve():return sources('new')
    result=await run(sources(),compose,retrieve)
    assert seen==['old','new'] and result['retries']==1
    assert result['decision']=='SUFFICIENT' and result['sources'][0]['chunk_id']=='new'
    assert result['events']==['compose','assess:RETRIEVE','retrieve','compose','assess:SUFFICIENT']


@pytest.mark.asyncio
async def test_still_missing_stops_at_one_retry_and_retains_unknown_intent():
    calls=0
    async def compose(s):return DocumentAnswer(unanswered=['Missing condition'])
    async def retrieve():
        nonlocal calls
        calls+=1;return sources('new')
    result=await run(sources(),compose,retrieve)
    assert calls==1 and result['decision']=='RETRY_LIMIT'
    assert result['draft'].points==[] and result['draft'].unanswered==['Missing condition']


@pytest.mark.asyncio
async def test_same_sources_do_not_trigger_another_paid_composition():
    calls=0
    async def compose(s):
        nonlocal calls
        calls+=1;return DocumentAnswer(unanswered=['Missing condition'])
    async def retrieve():return sources()
    result=await run(sources(),compose,retrieve)
    assert calls==1 and result['decision']=='NO_NEW_CONTEXT'


@pytest.mark.parametrize('error',[RuntimeError,asyncio.TimeoutError])
@pytest.mark.asyncio
async def test_retrieval_error_keeps_prior_draft_and_citation_order(error):
    old=sources()
    async def compose(s):return DocumentAnswer(unanswered=['Missing condition'])
    async def retrieve():raise error('private provider details')
    result=await run(old,compose,retrieve)
    assert result['sources']==old and result['decision']=='RETRIEVAL_FAILED'
    assert 'private provider' not in str(result['events'])


@pytest.mark.asyncio
async def test_retry_composition_failure_never_rebinds_old_draft_to_new_ids():
    old=sources();new=sources('new');new[0]['id']='S2'
    first=answer(old);first.unanswered=['Another condition']
    async def compose(s):
        if s==old:return first
        raise ValueError('temporary failure')
    async def retrieve():return new
    result=await run(old,compose,retrieve)
    assert result['draft']==first and result['sources']==old
    assert result['draft'].points[0].source_id==result['sources'][0]['id']
    assert result['decision']=='RETRY_SYNTHESIS_FAILED'


@pytest.mark.parametrize('disabled,expired',[(True,False),(False,True)])
@pytest.mark.asyncio
async def test_disabled_or_expired_retry_never_searches(disabled,expired):
    async def compose(s):return DocumentAnswer(unanswered=['Missing'])
    async def retrieve():raise AssertionError('must not retrieve')
    result=await run(sources(),compose,retrieve,allow_retry=not disabled,retrieval_deadline=perf_counter()-1 if expired else perf_counter()+4)
    assert result['retries']==0
    assert result['decision']==('RETRY_DISABLED' if disabled else 'DEADLINE')


@pytest.mark.asyncio
async def test_cancel_propagates_without_retry_or_second_composition():
    entered=asyncio.Event()
    async def compose(s):return DocumentAnswer(unanswered=['Missing'])
    async def retrieve():
        entered.set();await asyncio.Event().wait()
    task=asyncio.create_task(run(sources(),compose,retrieve))
    await asyncio.wait_for(entered.wait(),1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task


@pytest.mark.asyncio
async def test_concurrent_chats_do_not_share_state():
    async def compose(s):
        await asyncio.sleep(0)
        return answer(s)
    async def retrieve():raise AssertionError('must not retrieve')
    a,b=await asyncio.gather(run(sources('a'),compose,retrieve),run(sources('b'),compose,retrieve))
    assert a['sources'][0]['chunk_id']=='a' and b['sources'][0]['chunk_id']=='b'


@pytest.mark.asyncio
async def test_retry_budget_cannot_expand_beyond_existing_context_limits():
    async def compose(s):return DocumentAnswer(unanswered=['Missing'])
    async def retrieve():return [dict(sources(str(i))[0],id='S'+str(i)) for i in range(9)]
    result=await run(sources(),compose,retrieve)
    assert result['decision']=='RETRIEVAL_FAILED' and result['sources'][0]['chunk_id']=='old'


@pytest.mark.asyncio
async def test_invalid_binding_is_not_treated_as_sufficient():
    async def compose(s):return DocumentAnswer(image_source_ids=['nonexistent'])
    async def retrieve():return sources('new')
    result=await run(sources(),compose,retrieve)
    assert result['retries']==1 and result['decision']=='RETRY_LIMIT'


@pytest.mark.parametrize('find_new_condition,bad_semantics',[(True,False),(False,False),(True,True)])
def test_advisor_uses_scoped_read_only_retry_and_keeps_verifier(monkeypatch,tmp_path,find_new_condition,bad_semantics):
    import json
    from uuid import uuid4
    import langchain_google_genai
    from app.agents import advisor
    from app.agents.session_store import session_store
    from tests.test_rag_chat import db_session, settings
    schemas=[];tool_arguments=[]
    class Fake:
        def __init__(self,**kwargs):pass
        def with_structured_output(self,schema,method=None):
            class Invoker:
                async def ainvoke(self,messages):
                    schemas.append(schema.__name__)
                    if schema.__name__=='DialogueRoute':return dict(intent='BUSINESS')
                    if schema.__name__=='ExecutionPlanProposal':
                        return dict(steps=[dict(id='source',tool='search_official_documents',arguments=dict(query='normalized terms',program='IT',cohort='K70',top_k=8),depends_on=[])])
                    payload=json.loads(messages[-1].content)
                    if schema.__name__=='DocumentReview':
                        return dict(checks=[dict(point_index=i,supported=p['content']!='Unsupported assertion.',reason='Exact public fixture condition.') for i,p in enumerate(payload['draft']['points'])])
                    assert schema.__name__=='DocumentAnswer'
                    found=next((s for s in payload['sources'] if any(p['text']=='The source has a condition.' for p in s['paragraphs'])),None)
                    if found:return answer([found])
                    if bad_semantics:return DocumentAnswer(points=[dict(question='Condition',content='Unsupported assertion.',source_id='S1',paragraph_ids=['P1'])])
                    return DocumentAnswer(unanswered=['Condition?'])
            return Invoker()
    def execute(**kwargs):
        assert kwargs['name']=='search_official_documents' and kwargs['llm_only']
        tool_arguments.append(kwargs['arguments'])
        found=find_new_condition and len(tool_arguments)==2
        item=trace('The source has a condition.' if found else 'General heading only.')
        item.update(call_id=kwargs['call_id'],arguments=kwargs['arguments'],request_id=kwargs['request_id'])
        item['output']['reference_links'][0]['chunk_id']='new' if found else 'old'
        session_store.add_trace(kwargs['session_id'],item)
        return item['output'],item
    monkeypatch.setattr(langchain_google_genai,'ChatGoogleGenerativeAI',Fake)
    monkeypatch.setattr(advisor,'get_settings',lambda:settings(tmp_path/'rag.sqlite3'))
    monkeypatch.setattr(advisor,'execute_tool',execute)
    sid='graph-'+uuid4().hex;question='Explain the condition in the document'
    try:
        with db_session() as db:result=asyncio.run(advisor.answer(question,None,db,sid))
        assert len(tool_arguments)==2 and tool_arguments[1]==dict(tool_arguments[0],query=question)
        graph=next(t for t in result.tool_calls if t['name']=='__document_rag_graph__')
        if find_new_condition:
            assert schemas.count('DocumentAnswer')==2 and schemas.count('DocumentReview')==(2 if bad_semantics else 1)
            assert graph['output']['status']=='SUFFICIENT'
            assert any('The source has a condition.' in s.content for s in result.sections)
            assert all(not s.content or 'General heading only.' not in s.content for s in result.sections)
        else:
            assert schemas.count('DocumentAnswer')==1 and schemas.count('DocumentReview')==0
            assert graph['output']['status']=='NO_NEW_CONTEXT' and result.status=='UNKNOWN'
    finally:session_store.delete(sid)
