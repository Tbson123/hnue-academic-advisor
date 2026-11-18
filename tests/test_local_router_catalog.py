import json
from uuid import uuid4

import pytest

from app.agents import academic_tools, advisor
from app.agents.session_store import session_store
from app.schemas import AdvisorResponse
from tests.test_knowledge_catalog import catalog_store, add_source, form
from tests.test_local_router import response, task, wire
from tests.test_local_router_runtime import install_transport, local_runtime
from tests.test_rag_chat import db_session


@pytest.mark.asyncio
@pytest.mark.parametrize('group,page,item_count', [(None,1,0),('FORMS',1,10),('FORMS',2,3)])
async def test_local_inventory_does_not_depend_on_gemini_configuration_or_construct_it(
        monkeypatch, local_runtime, catalog_store, group, page, item_count):
    for index in range(13):
        add_source(catalog_store, f'Mẫu QA {index:02d}', document_type='FORM',
                   forms=[form(str(index), f'Mẫu QA {index:02d}')])
    local_runtime.knowledge_rag_path = catalog_store.path
    monkeypatch.setattr(academic_tools,'get_settings',lambda:local_runtime)
    calls=[]
    def handler(request):
        calls.append(json.loads(request.content))
        return response(wire([task('CATALOG','Xem danh mục',catalog_request={'group':group,'query':'','page':page,'page_size':10})]))
    def forbidden(*args,**kwargs):
        raise AssertionError('Catalog must not load retrieval/reranking models')
    monkeypatch.setattr(academic_tools,'_retrieve_official_documents',forbidden)
    monkeypatch.setattr(academic_tools,'_local_reranker',forbidden)
    install_transport(monkeypatch,handler)
    session_id=uuid4().hex
    with db_session() as db:
        actual=await advisor.answer('Cho mình xem danh mục đang có.',None,db,session_id)
    assert actual.status=='OK' and len(calls)==1
    block,=[b for b in actual.presentation_blocks if b.type=='catalog']
    assert block.catalog.total==13 and len(block.catalog.items)==item_count
    assert block.catalog.group==group and block.catalog.page==page
    assert [t['name'] for t in actual.tool_calls if not t['name'].startswith('__')]==['list_knowledge_catalog']
    route=next(t for t in actual.tool_calls if t['name']=='__intent_route__')
    assert route['arguments']['provider']=='local'
    assert not any(t['name'] in {'__plan_recovery__','__document_synthesis__'} for t in actual.tool_calls)
    saved=session_store.history(session_id)[-1]['content']
    assert AdvisorResponse.model_validate(saved).presentation_blocks[0].catalog.total==13


@pytest.mark.asyncio
async def test_fallback_catalog_keeps_python_fast_path(monkeypatch, local_runtime, catalog_store):
    import httpx
    from tests.test_local_router_fallback import cloud
    add_source(catalog_store, 'Văn bản QA')
    local_runtime.knowledge_rag_path = catalog_store.path
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: local_runtime)
    model = cloud(monkeypatch, local_runtime, {'intent': 'BUSINESS', 'catalog_request': {'group': 'ALL'}})
    install_transport(monkeypatch, lambda request: httpx.Response(503))
    with db_session() as db:
        actual = await advisor.answer('Xem danh mục', None, db, uuid4().hex)
    assert actual.status == 'OK' and len(model.calls) == len(model.constructions) == 1
    assert [t['name'] for t in actual.tool_calls if not t['name'].startswith('__')] == ['list_knowledge_catalog']
    assert any(t['name'] == '__verification__' for t in actual.tool_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize('fallback', [False, True])
async def test_records_plus_catalog_must_reach_gemini_planner(monkeypatch, local_runtime, catalog_store, fallback):
    import langchain_google_genai
    from tests.test_conversation_routing import FakeModel
    local_runtime.google_api_key = 'synthetic-key'
    local_runtime.gemini_model = 'synthetic-business-model'
    local_runtime.knowledge_rag_path = catalog_store.path
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: local_runtime)
    catalog = {'group': 'ALL', 'query': '', 'page': 1, 'page_size': 10}
    results = [{'intent': 'BUSINESS', 'catalog_request': catalog, 'requires_planner': True}] if fallback else []
    model = FakeModel(*results, {'intent': 'PERSONAL_CALCULATION', 'steps': [{
        'id': 'status', 'tool': 'get_academic_status', 'arguments_json': '{}'}]},
        {'status': 'NEEDS_INPUT', 'intent': 'academic_status', 'summary': 'Cần nhập bảng điểm.'})
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', lambda **kwargs: model)
    import httpx
    install_transport(monkeypatch, lambda request: httpx.Response(503) if fallback else response(wire([
        task('CATALOG', 'Xem danh mục', 'a', catalog_request=catalog),
        task('RECORDS', 'Xem GPA', 'b')])))
    with db_session() as db:
        actual = await advisor.answer('Xem danh mục và GPA của mình', None, db, uuid4().hex)
    assert [schema.__name__ for schema, _ in model.schemas] == (['FallbackDialogueRoute'] if fallback else []) + ['ExecutionPlanProposal', 'AdvisorModelOutput']
    assert len(model.calls) == 2 + fallback
    assert {t['name'] for t in actual.tool_calls if not t['name'].startswith('__')} == {
        'get_academic_status', 'list_knowledge_catalog'}
    assert actual.status == 'UNKNOWN' and actual.missing_inputs
    assert all(block.status != 'OK' for block in actual.result_blocks if block.tool_name == 'get_academic_status')
