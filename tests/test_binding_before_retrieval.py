import pytest
from copy import deepcopy

from app.agents import advisor
from app.agents.session_store import session_store
from tests.test_document_synthesis import trace

from tests.test_document_repair import audit, correction, point, synthesis_app


def graph(response):
    return next(t['output'] for t in response.tool_calls if t['name'] == '__document_rag_graph__')


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', [{'paragraph_ids':['P999']}, {'source_id':'S999'}, {'paragraph_ids':['P2']}])
async def test_available_source_binding_repaired_before_any_retrieval(synthesis_app,bad):
    execute,calls,_ = synthesis_app
    response=await execute({'points':[point(**bad)]},{'points':[correction()]})
    searches=[t for t in response.tool_calls if t['name']=='search_official_documents']
    assert len(searches)==1 and graph(response)['retries']==0
    assert graph(response)['status']=='SUFFICIENT'
    assert audit(response)['repair']['status']=='REPAIRED' and len(calls)==3
    assert any('15 ngày' in s.content for s in response.sections)


@pytest.mark.asyncio
async def test_unsuccessful_repair_still_gets_one_bounded_retrieval(synthesis_app):
    execute,calls,_=synthesis_app
    response=await execute({'points':[point(paragraph_ids=['P999'])]},{'points':[]})
    assert graph(response)['retries']==1 and graph(response)['status']=='NO_NEW_CONTEXT'
    assert len([t for t in response.tool_calls if t['name']=='search_official_documents'])==2
    assert audit(response)['repair']['status']=='REJECTED' and len(calls)==3
    assert not any('15 ngày' in s.content for s in response.sections)


@pytest.mark.asyncio
async def test_valid_part_is_preserved_while_repair_fails_and_retrieval_finds_nothing(synthesis_app):
    execute,_,_=synthesis_app
    response=await execute({'points':[point('Nơi nộp','Nộp tại Văn phòng khoa.',paragraph_ids=['P2']),
        point(paragraph_ids=['P999'])]},{'points':[]})
    assert any('Văn phòng khoa' in s.content for s in response.sections)
    assert not any('15 ngày' in s.content for s in response.sections)
    assert graph(response)['retries']==1
    assert audit(response)['remaining_rejected_points']==[dict(source_id='S1',paragraph_ids=['P999'],reason='UNKNOWN_PARAGRAPH')]


@pytest.mark.asyncio
async def test_early_validation_keeps_rejected_image_audit(synthesis_app):
    execute,_,_=synthesis_app
    response=await execute({'points':[point()],'image_source_ids':['S999']},
        route={'intent':'BUSINESS','presentation':'IMAGES'})
    assert audit(response)['rejected_image_ids']==['S999']
    assert not any(b.type=='source_table'for b in response.presentation_blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize('retry_fails',[False,True])
async def test_retrieval_after_failed_binding_repair_keeps_draft_sources_and_audit_atomic(synthesis_app,monkeypatch,retry_fails):
    execute,calls,_=synthesis_app
    searches=[]
    def tool(**kwargs):
        searches.append(kwargs)
        found=kwargs.get('document_retry',False)
        item=trace('Hồ sơ được xử lý trong 15 ngày.' if found else 'Nộp tại Văn phòng khoa.')
        ref=item['output']['reference_links'][0]
        ref.update(chunk_id='new'if found else'old')
        item.update(call_id=kwargs['call_id'],arguments=kwargs['arguments'],request_id=kwargs['request_id'])
        session_store.add_trace(kwargs['session_id'],item)
        return item['output'],item
    monkeypatch.setattr(advisor,'execute_tool',tool)
    original={'points':[point('Nơi nộp','Nộp tại Văn phòng khoa.'),point(paragraph_ids=['P999'])]}
    def second(messages):
        if retry_fails:raise RuntimeError('service stopped')
        import json
        payload=json.loads(messages[-1].content)
        source=next(s for s in payload['sources'] if s['paragraphs'][0]['text']=='Hồ sơ được xử lý trong 15 ngày.')
        return {'points':[point('Nơi nộp','Nộp tại Văn phòng khoa.'),point(source_id=source['id'])]}
    response=await execute(deepcopy(original),{'points':[]},second)
    assert len(searches)==2 and searches[1].get('document_retry')is True
    assert any('Văn phòng khoa' in s.content for s in response.sections)
    if retry_fails:
        assert graph(response)['status']=='RETRY_SYNTHESIS_FAILED'
        assert not any('15 ngày' in s.content for s in response.sections)
        assert audit(response)['repair']['status']=='REJECTED'
        assert audit(response)['remaining_rejected_points']==[dict(source_id='S1',paragraph_ids=['P999'],reason='UNKNOWN_PARAGRAPH')]
    else:
        assert graph(response)['status']=='SUFFICIENT'
        assert any('15 ngày' in s.content for s in response.sections)
        assert audit(response)['remaining_rejected_points']==[]
        assert audit(response)['repair']['status']=='NOT_NEEDED'
    assert original['points'][1]['paragraph_ids']==['P999']
