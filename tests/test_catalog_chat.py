import json
from uuid import uuid4

import pytest

from app.agents import academic_tools, advisor
from app.agents.session_store import session_store
from app.schemas import AdvisorResponse
from app.services.conversation_routing import DialogueRoute, compact_context
from app.services.knowledge_catalog import CatalogRequest
from tests.test_knowledge_catalog import add_source, form, catalog_store
from tests.test_rag_chat import db_session, settings


def test_conversation_cannot_carry_inventory_request():
    with pytest.raises(ValueError):
        DialogueRoute(intent='CONVERSATION',reply='Không thể liệt kê',catalog_request=CatalogRequest())


def test_followup_context_keeps_catalog_group_page_titles_and_urls():
    history=[{'role':'assistant','content':{'presentation_blocks':[{
        'type':'catalog','catalog':{'group':'FORMS','query':'','page':2,'pages':3,'items':[
            {'title':'Mẫu đã liệt kê','source_url':'https://example.org/one'}]}}],
        'tool_calls':[{'account':'PRIVATE_SENTINEL'}]}}]
    context=compact_context(history)
    assert context[0]['content']['catalog']['group']=='FORMS'
    assert context[0]['content']['catalog']['page']==2
    assert context[0]['content']['source_urls']==['https://example.org/one']
    assert 'PRIVATE_SENTINEL' not in json.dumps(context)


def test_catalog_guard_does_not_append_content_search():
    from app.agents.planner_runtime import ExecutionPlan,PlanStep
    plan=ExecutionPlan(steps=[PlanStep(id='catalog',tool='list_knowledge_catalog',arguments={'group':'FORMS'})])
    assert advisor._augment_execution_plan('Có bao nhiêu biểu mẫu?',plan).model_dump()==plan.model_dump()


def test_semantic_inventory_and_source_tasks_are_both_preserved():
    from app.agents.planner_runtime import ExecutionPlan,PlanStep
    request=DialogueRoute(intent='BUSINESS',catalog_request=CatalogRequest(group='FINANCE'),
        search_requests=[dict(query='Điều kiện học bổng',search_intent='CONTENT')])
    plan=advisor._apply_semantic_source_request(ExecutionPlan(steps=[
        PlanStep(id='s',tool='search_official_documents',arguments={'query':'Điều kiện học bổng'})]),request)
    assert {s.tool for s in plan.steps}=={'list_knowledge_catalog','search_official_documents'}


@pytest.mark.asyncio
@pytest.mark.parametrize('catalog_request',[{}, {'group':'FORMS'}, {'group':'FORMS','page':2}])
async def test_inventory_uses_one_semantic_call_then_exact_tool_without_search_or_finalizer(monkeypatch,catalog_store,catalog_request):
    import langchain_google_genai
    for i in range(13):
        add_source(catalog_store,f'Mẫu {i:02d}',document_type='FORM',forms=[form(str(i),f'Mẫu {i:02d}')])
    config=settings(catalog_store.path)
    config.gemini_routing_timeout_seconds=3
    monkeypatch.setattr(advisor,'get_settings',lambda:config)
    monkeypatch.setattr(academic_tools,'get_settings',lambda:config)
    monkeypatch.setattr(session_store,'persistence',None)
    sid='inventory-'+uuid4().hex
    calls=[]
    class Model:
        def __init__(self,**kwargs):pass
        def with_structured_output(self,schema,method=None):
            class Invoker:
                async def ainvoke(self,messages):
                    calls.append(schema.__name__)
                    assert schema.__name__=='DialogueRoute', 'Inventory must not need a planner/finalizer request'
                    return dict(intent='BUSINESS',reply='',catalog_request=catalog_request)
            return Invoker()
    def forbidden(*args,**kwargs):
        raise AssertionError('Inventory must not load retrieval or reranking models')
    monkeypatch.setattr(langchain_google_genai,'ChatGoogleGenerativeAI',Model)
    monkeypatch.setattr(academic_tools,'_retrieve_official_documents',forbidden)
    monkeypatch.setattr(academic_tools,'_local_reranker',forbidden)
    with db_session() as db:
        response=await advisor.answer('Cho mình danh mục để chọn nhé',None,db,sid)
    assert response.status=='OK'
    assert calls==['DialogueRoute']
    assert [t['name'] for t in response.tool_calls if not t['name'].startswith('__')]==['list_knowledge_catalog']
    assert response.execution_plan[0]['tool']=='list_knowledge_catalog'
    block=next(b for b in response.presentation_blocks if b.type=='catalog')
    assert block.catalog.total==13
    assert len(block.catalog.items)==(3 if catalog_request.get('page')==2 else 10 if catalog_request.get('group') else 0)
    assert AdvisorResponse.model_validate(response.model_dump()).presentation_blocks[0].type=='catalog'
    assert session_store.history(sid)[-1]['content']['presentation_blocks'][0]['catalog']['total']==13


@pytest.mark.asyncio
async def test_catalog_api_auth_validation_pagination_and_source_detail(monkeypatch,catalog_store):
    from app.core.config import get_settings
    from tests.test_api import api_client
    config=get_settings().model_copy(update={'knowledge_rag_path':catalog_store.path,'knowledge_database_url':None})
    monkeypatch.setattr('app.core.config.get_settings',lambda:config)
    add_source(catalog_store,'Đơn có hai trang',document_type='FORM',forms=[form()])
    async with api_client() as client:
        headers=dict(client.headers)
        client.headers.pop('Authorization')
        assert (await client.get('/api/knowledge/catalog')).status_code==401
        client.headers.update(headers)
        response=await client.get('/api/knowledge/catalog?group=FORMS')
        assert response.status_code==200,response.text
        page=response.json()
        assert page['total']==1 and len(page['items'])==1
        detail=await client.get('/api/knowledge/catalog/'+page['items'][0]['item_id'])
        assert detail.status_code==200 and len(detail.json()['images'])==2
        for query in ['page=0','page_size=200','group=INVALID']:
            assert (await client.get('/api/knowledge/catalog?'+query)).status_code==422
        assert (await client.get('/api/knowledge/catalog/'+'0'*64)).status_code==404
        assert (await client.get('/api/knowledge/catalog/not-an-id')).status_code==404
        monkeypatch.setattr('app.core.config.get_settings',lambda:config.model_copy(update={'knowledge_rag_path':catalog_store.path.parent/'absent.sqlite3'}))
        unavailable=await client.get('/api/knowledge/catalog')
        assert unavailable.status_code==503 and 'absent.sqlite3' not in unavailable.text


def test_real_advisor_history_compaction_keeps_inventory_followup_context():
    raw=[{'role':'assistant','content':{'status':'OK','presentation_blocks':[
        {'type':'catalog','catalog':{'group':'FORMS','query':'','page':2,'pages':4,'items':[]}}
    ],'tool_calls':[{'secret':'EXCLUDE_ME'}]}}]
    context=compact_context(advisor._conversation_for_finalizer(raw))
    assert context[0]['content']['catalog']['group']=='FORMS'
    assert context[0]['content']['catalog']['page']==2
    assert 'EXCLUDE_ME' not in json.dumps(context)
