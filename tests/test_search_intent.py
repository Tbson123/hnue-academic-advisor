import pytest
from pydantic import ValidationError

from app.agents import academic_tools, advisor
from app.agents.planner_runtime import ExecutionPlan, PlanStep, PlanFallback
from app.services.conversation_routing import DialogueRoute, route_conversation
from app.services.knowledge_answers import compact_reference_sections
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_conversation_routing import FakeModel
from tests.test_form_discovery import form_archive, QUERY, URL
from tests.test_rag_chat import settings


QUESTION = 'Cán bộ đã ký đơn rồi thì ai phê duyệt đề nghị cuối cùng?'
BODY = 'Quy trình xét đề nghị\n\nBước 1. Cán bộ kiểm tra và ký đơn.\n\nBước 2. Cấp có thẩm quyền phê duyệt đề nghị.'


def procedure_archive(tmp_path):
    store, version = form_archive(tmp_path)
    with store.connection() as db:
        db.execute('UPDATE knowledge_chunks SET text=? WHERE version_id=?', [BODY, version])
        child = db.execute("SELECT id FROM knowledge_chunks WHERE version_id=? AND level='CHILD'", [version]).fetchone()[0]
    return store, version, [dict(chunk_id=child, version_id=version)]


def test_content_question_with_word_form_keeps_body_evidence_by_default(tmp_path):
    store, version, candidates = procedure_archive(tmp_path)
    refs = HybridRetriever(store).discover_source_links(QUESTION, candidates=candidates)
    assert any(r['version_id']==version and 'Cấp có thẩm quyền phê duyệt' in r['excerpt'] for r in refs)


def test_explicit_content_does_not_require_filename_similarity(tmp_path):
    store, version, candidates = procedure_archive(tmp_path)
    refs = HybridRetriever(store).discover_source_links(QUESTION, candidates=candidates, search_intent='CONTENT')
    assert refs and refs[0]['version_id']==version
    assert refs[0]['metadata']['retrieval_selection']['search_intent']=='CONTENT'
    sections = compact_reference_sections(refs[0], QUESTION)
    assert 'Cấp có thẩm quyền phê duyệt' in sections[0]['content']
    assert 'Chưa tìm thấy liên kết' not in sections[0]['content']
    response=advisor._deterministic_response('fixture','fixture',[dict(name='search_official_documents',
        call_id='source',arguments={'query':QUESTION,'search_intent':'CONTENT'},
        output={'status':'NEEDS_REVIEW','reference_links':refs})])
    assert 'Chưa tìm thấy liên kết' not in response.summary
    assert any('Cấp có thẩm quyền phê duyệt' in section.content for section in response.sections)


def test_form_intent_still_checks_archive_and_provenance(tmp_path):
    store, version = form_archive(tmp_path)
    refs = HybridRetriever(store).discover_source_links(QUERY, candidates=[], search_intent='FORM')
    assert refs and refs[0]['version_id']==version and refs[0]['source_url']==URL
    assert refs[0]['metadata']['retrieval_selection']['search_intent']=='FORM'
    with store.connection() as db:
        db.execute("UPDATE knowledge_metadata_revisions SET verification_status='REVOKED' WHERE version_id=?", [version])
    assert not HybridRetriever(store).discover_source_links(QUERY, candidates=[], search_intent='FORM')


def test_content_intent_cannot_bypass_known_scope(tmp_path):
    store, version, candidates = procedure_archive(tmp_path)
    store.review_metadata(version, verification_status='NEEDS_REVIEW', document_type='FORM',
        scope='PROGRAM', program='OTHER', note='Synthetic scope', actor='test')
    assert not HybridRetriever(store).discover_source_links(QUESTION, candidates=candidates,
        search_intent='CONTENT', program='REQUESTED')


@pytest.mark.parametrize('intent', ['CONTENT','FORM','LINK','PREVIEW'])
def test_every_search_intent_keeps_full_query_for_dense_and_reranker(tmp_path, monkeypatch, intent):
    store, _ = form_archive(tmp_path)
    config = settings(store.path, mode='hybrid')
    config.knowledge_embedding_model_path = '/configured/embedding'
    config.knowledge_reranker_model_path = '/configured/reranker'
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: config)
    embedder, reranker = object(), object()
    monkeypatch.setattr(academic_tools, '_local_embedder', lambda *a, **kw: embedder)
    monkeypatch.setattr(academic_tools, '_local_reranker', lambda *a, **kw: reranker)
    seen = []
    monkeypatch.setattr(academic_tools.HybridRetriever, 'hybrid', lambda self, query, *a, **kw: seen.append((query,a,kw)) or [])
    academic_tools._retrieve_official_documents(store,
        academic_tools.OfficialDocumentSearchInput(query=QUESTION, search_intent=intent), review=True)
    assert seen[0][0]==QUESTION.lower()
    assert seen[0][1] == (embedder, reranker)
    assert seen[0][2]['search_intent']==intent
    assert seen[0][2]['top_k']==40 and seen[0][2]['reranker_top_k']==32


def test_mixed_resource_and_explanation_keep_separate_intents_and_fallbacks():
    route = DialogueRoute(intent='BUSINESS', search_requests=[
        dict(query='Ai phê duyệt đơn đề nghị?', search_intent='CONTENT'),
        dict(query='Lấy mẫu đề nghị', search_intent='FORM'),
    ], presentation='IMAGES')
    plan = ExecutionPlan(steps=[PlanStep(id='source', tool='search_official_documents',
        arguments={'query':'old'}, fallback=PlanFallback(tool='search_official_documents', arguments={'query':'broad'}))])
    result = advisor._apply_semantic_source_request(plan, route)
    assert [(s.arguments['query'],s.arguments['search_intent']) for s in result.steps]==[
        ('Ai phê duyệt đơn đề nghị?','CONTENT'),('Lấy mẫu đề nghị','FORM')]
    assert result.steps[0].fallback.arguments['search_intent']=='CONTENT'
    assert advisor._apply_semantic_source_request(result, route)==result


@pytest.mark.asyncio
async def test_router_deduplicates_by_query_and_intent_without_losing_mixed_task():
    query='Đơn đề nghị cho sinh viên'
    model = FakeModel(dict(intent='BUSINESS', search_requests=[
        dict(query=query, search_intent='CONTENT'), dict(query=query, search_intent='FORM'),
        dict(query=' '+query+' ', search_intent='CONTENT')]))
    route,_ = await route_conversation(model, 'Giải thích và gửi mẫu cho em', [], 1)
    assert [(r.query,r.search_intent) for r in route.search_requests]==[(query,'CONTENT'),(query,'FORM')]


def test_new_schema_requires_purpose_but_reads_legacy_queries_as_content():
    schema=DialogueRoute.model_json_schema()
    assert 'search_requests' in schema['properties'] and 'search_queries' not in schema['properties']
    source=schema['$defs']['SourceSearch']
    assert {'query','search_intent'} <= set(source['required'])
    legacy=DialogueRoute(intent='BUSINESS',search_queries=['Ai ký đơn này?'])
    assert legacy.search_queries==['Ai ký đơn này?']
    assert legacy.search_requests[0].search_intent=='CONTENT'
    assert academic_tools.OfficialDocumentSearchInput(query='Ai ký đơn này?').search_intent=='CONTENT'


@pytest.mark.parametrize('source_request', [dict(query='tìm nguồn'),dict(query='tìm nguồn',search_intent='AUTO')])
def test_missing_or_ambiguous_purpose_not_accepted_in_new_requests(source_request):
    with pytest.raises(ValidationError):
        DialogueRoute(intent='BUSINESS',search_requests=[source_request])


def test_two_query_representations_cannot_silently_disagree():
    with pytest.raises(ValidationError):
        DialogueRoute(intent='BUSINESS',search_queries=['one'],search_requests=[dict(query='two',search_intent='FORM')])


def test_sdk_prepares_nested_intents_without_any_network_invocation():
    from langchain_google_genai import ChatGoogleGenerativeAI
    model=ChatGoogleGenerativeAI(model='gemini-3.8-flash',api_key='synthetic-key',max_retries=0,temperature=None,thinking_level='medium')
    runnable=model.with_structured_output(DialogueRoute,method='json_schema')
    params=model._prepare_params(None,**runnable.steps[0].kwargs).model_dump(mode='json',exclude_none=True)
    schema=params['response_json_schema']
    assert params['response_mime_type']=='application/json'
    assert set(schema['$defs']['SourceSearch']['properties']['search_intent']['enum'])=={'CONTENT','FORM','LINK','PREVIEW'}
    assert 'search_requests' in schema['properties'] and 'search_queries' not in schema['properties']


def test_non_search_fallback_keeps_purpose_of_its_source_query():
    route=DialogueRoute(intent='BUSINESS',search_requests=[dict(query='Mẫu đề nghị',search_intent='FORM')])
    plan=ExecutionPlan(steps=[PlanStep(id='status',tool='get_academic_status',
        fallback=PlanFallback(tool='search_official_documents',arguments={'query':'old'}))])
    result=advisor._apply_semantic_source_request(plan,route)
    fallback=next(s.fallback for s in result.steps if s.id=='status')
    assert fallback.arguments['query']=='Mẫu đề nghị' and fallback.arguments['search_intent']=='FORM'


def test_conversation_cannot_smuggle_a_typed_source_request():
    with pytest.raises(ValidationError):
        DialogueRoute(intent='CONVERSATION',reply='Mình đây.',search_requests=[dict(query='tìm nguồn',search_intent='CONTENT')])
    with pytest.raises(ValidationError):
        academic_tools.OfficialDocumentSearchInput(query='tìm nguồn',search_intent='AUTO')
