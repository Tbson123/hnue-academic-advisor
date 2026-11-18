import json
from uuid import uuid4

import pytest

from app.agents import academic_tools, advisor
from app.agents.session_store import session_store
from app.services.router_dispatch import compile_document_plan, dispatch_route
from app.services.router_plan import validate_plan
from tests.test_local_router import task, wire, response
from tests.test_local_router_runtime import install_transport, local_runtime
from tests.test_rag_chat import db_session


def test_form_and_content_keep_separate_sources_and_scopes():
    sources = [{'index':1,'url':'https://example.org/form'}, {'index':2,'url':'https://example.org/rules'}]
    plan = validate_plan(wire([
        task('FORM','Mẫu đăng ký', 'form', selected_source_indexes=[1]),
        task('CONTENT','Toàn bộ quy định', 'rules', selected_source_indexes=[2], scope='WHOLE_DOCUMENT')]), sources)
    compiled = compile_document_plan(plan,sources)
    assert [s.tool for s in compiled.steps] == ['search_official_documents'] * 2
    assert compiled.steps[0].arguments['search_intent'] == 'FORM'
    assert compiled.steps[0].arguments['source_urls'] == ['https://example.org/form']
    assert compiled.steps[0].arguments['source_mode'] == 'SEARCH'
    assert compiled.steps[1].arguments['source_urls'] == ['https://example.org/rules']
    assert compiled.steps[1].arguments['source_mode'] == 'OVERVIEW'
    assert dispatch_route(plan,sources).intent == 'BUSINESS'


@pytest.mark.parametrize('tasks,clarifications,reply', [
    ([task('RECORDS','Đọc lịch đã lưu')], [], ''),
    ([task()], [{'question':'Bạn muốn mẫu nào?','blocked_task_ids':['t1']}], ''),
    ([task()], [], 'Một lời giải thích độc lập.'),
])
def test_unsupported_or_unresolved_work_is_not_silently_discarded(tasks,clarifications,reply):
    assert compile_document_plan(validate_plan(wire(tasks,clarifications,reply),[]),[]) is None


def test_no_query_truncation_or_invented_sources():
    with pytest.raises(ValueError):
        compile_document_plan(validate_plan(wire([task(request='x'*501)]),[]),[])
    with pytest.raises(ValueError):
        validate_plan(wire([task(selected_source_indexes=[99])]),[])


@pytest.mark.parametrize('requests,message,expected', [
    ([task('FORM','Mẫu nghỉ học','form'), task('CONTENT','Thủ tục nộp đơn nghỉ học','procedure')],
     'Tìm mẫu và thủ tục nghỉ học.',
     [('FORM','Mẫu nghỉ học',[],'SEARCH'), ('CONTENT','Thủ tục nộp đơn nghỉ học',[],'SEARCH')]),
    ([task('FORM','Mẫu kiểm tra chuyển khoản','form'),
      task('CONTENT','Tóm tắt toàn bộ quy định','rules',selected_source_indexes=[1],scope='WHOLE_DOCUMENT')],
     'Tìm mẫu kiểm tra chuyển khoản trong kho và tóm tắt toàn bộ https://example.org/rules.',
     [('FORM','Mẫu kiểm tra chuyển khoản',[],'SEARCH'),
      ('CONTENT','Tóm tắt toàn bộ quy định',['https://example.org/rules'],'OVERVIEW')]),
])
@pytest.mark.asyncio
async def test_advisor_executes_both_requests_without_gemini_planner(monkeypatch, local_runtime, requests, message, expected):
    import langchain_google_genai
    local_runtime.local_router_python_dispatch = True
    local_runtime.google_api_key = 'synthetic-key'
    local_runtime.gemini_model = 'synthetic'
    calls = []; schemas = []; source_modes = []
    from app.services import document_synthesis
    original_collection = document_synthesis.collect_sources
    def collect(traces, query, *, source_mode='SEARCH'):
        source_modes.append(source_mode)
        return original_collection(traces, query, source_mode=source_mode)
    monkeypatch.setattr(document_synthesis, 'collect_sources', collect)
    class Model:
        def with_structured_output(self,schema,**kwargs):
            schemas.append(schema.__name__)
            if schema.__name__ == 'ExecutionPlanProposal':
                raise AssertionError('Document dispatch must not ask Gemini for a plan')
            class Output:
                async def ainvoke(self,*args,**kwargs):
                    raise ValueError('No generated answer needed for this synthetic missing-source case')
            return Output()
    monkeypatch.setattr(langchain_google_genai,'ChatGoogleGenerativeAI',lambda **kwargs:Model())
    install_transport(monkeypatch,lambda request:response(wire(requests)))
    def execute(**kwargs):
        calls.append((kwargs['name'],kwargs['arguments']))
        trace={'name':kwargs['name'],'call_id':kwargs['call_id'],'request_id':kwargs['request_id'],
            'arguments':kwargs['arguments'],'output':{'status':'UNKNOWN','data':None,'missing_data':['Nguồn giả lập chưa có.']},
            'error':None,'duration_ms':0}
        session_store.add_trace(kwargs['session_id'],trace)
        return trace['output'], trace
    monkeypatch.setattr(advisor,'execute_tool',execute)
    with db_session() as db:
        result=await advisor.answer(message,None,db,uuid4().hex)
    assert 'ExecutionPlanProposal' not in schemas
    assert [(a['search_intent'],a['query'],a['source_urls'],a['source_mode']) for _,a in calls] == expected
    assert len(result.execution_plan) == 2
    # Whole-document work must retain the overview context budget even when
    # another independent task is a normal FORM search.
    assert source_modes[0] == ('OVERVIEW' if any(item[3]=='OVERVIEW' for item in expected) else 'SEARCH')
