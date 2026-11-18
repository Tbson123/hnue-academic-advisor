import asyncio
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents import advisor
from app.agents.session_store import session_store
from app.agents.tools import catalog, execute_tool
from app.core.database import Base
from app.models.entities import AppUser
from app.schemas import AdvisorResponse, AdvisorResultBlock


def sid(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


def db_session() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return Session(engine)


def test_tool_catalog_exposes_only_active_tools_and_traces_failures():
    assert {row['name'] for row in catalog()} == {
        'list_knowledge_catalog', 'search_official_documents', 'calculate_tuition', 'get_class_schedule'}
    with db_session() as db:
        result, trace = execute_tool(name='get_class_schedule', arguments={'scope':'INVALID'},
            session_id=sid('invalid'), db=db, request_id='invalid')
        assert result['status'] == 'INVALID_ARGUMENTS' and trace['error']['type'] == 'ValidationError'
        result, trace = execute_tool(name='get_academic_status', arguments={},
            session_id=sid('retired'), db=db, request_id='retired', confirmed=True)
        assert result['status'] == 'UNSUPPORTED' and not result.get('confirmation_token')


def test_new_chat_has_no_transcript_payload_and_keeps_conversation_isolated():
    source, clone = sid('source'), sid('clone')
    session_store.replace_transcript(source, [{'course_code':'SYNTHETIC101','grade_point':4}])
    session_store.add_exchange(source, 'Câu hỏi cũ', {'summary':'Kết quả cũ'})
    created=session_store.create(clone)
    assert 'transcript' not in created and created['history'] == []
    assert session_store.transcript(clone)[0] == []
    assert session_store.delete(clone) is True


def test_tool_loop_returns_typed_schedule_with_real_trace(monkeypatch):
    session_id=sid('graph')
    response=run_advisor(monkeypatch, session_id, 'Lịch học hôm nay thế nào?', [valid_final()])
    assert isinstance(response, AdvisorResponse) and response.status == 'OK'
    assert response.evidence_tool_call_ids == ['llm_call_schedule']
    trace=next(t for t in response.tool_calls if t['name']=='get_class_schedule')
    assert trace['description'] and trace['input_schema'] and trace['output_schema']
    assert response.working_memory['llm_call_schedule']['outcome']=='usable'
    assert response.execution_rounds==[['llm_call_schedule']]
    assert response.verification['status']=='VERIFIED'
    assert FakeChatGemini.direct_invocations==0
    assert 'transcript_version' not in session_store.history(session_id)[-1]['content']


def test_missing_tuition_inputs_are_visible_without_guessing_prices(monkeypatch):
    response=run_advisor(monkeypatch,sid('tuition'),'Ước tính học phí giúp mình',[],
        plans=[valid_plan('calculate_tuition',step_id='tuition')])
    assert response.status=='NEEDS_INPUT' and response.missing_inputs
    assert not response.actions


def test_no_progress_fallback_exists_for_retired_personal_features():
    import pytest
    with pytest.raises(ValueError):
        advisor._fallback_execution_plan('GPA của mình bao nhiêu và nên học môn nào?')


def test_registration_limit_remains_a_source_request():
    question='Học lực yếu được đăng ký tối đa bao nhiêu tín chỉ?'
    seed=advisor.ExecutionPlan(steps=[advisor.PlanStep(id='rule',tool='search_official_documents',arguments={'query':question})])
    assert [step.tool for step in advisor._augment_execution_plan(question,seed).steps]==['search_official_documents']


def test_model_cannot_reactivate_a_removed_tool(monkeypatch):
    request=valid_plan('restore_transcript_revision',{'revision':1},'invented')
    response=run_advisor(monkeypatch,sid('removed'),'Khôi phục bảng điểm cũ giúp mình',[],plans=[request,request])
    assert response.status!='NEEDS_CONFIRMATION' and not response.actions
    assert not any(block.tool_name=='restore_transcript_revision' and block.status=='OK' for block in response.result_blocks)


def test_invalid_final_output_retries_then_renders_current_tool_evidence(monkeypatch):
    response=run_advisor(monkeypatch,sid('invalid-final'),'Lịch học hôm nay?', [{},{'status':'OK'}])
    assert response.status=='OK'
    validation=next(t for t in response.tool_calls if t['name']=='__final_response_validation__')
    assert validation['arguments']=={'attempts':2,'failure_kind':'SCHEMA'}
    assert response.result_blocks[0].tool_name=='get_class_schedule'


def test_invented_evidence_id_is_rejected_without_another_finalizer_call(monkeypatch):
    unsafe=valid_final()
    unsafe['evidence_tool_call_ids']=['invented-call']
    response=run_advisor(monkeypatch,sid('grounding'),'Lịch hôm nay?', [unsafe])
    assert len(FakeChatGemini.final_prompts)==1
    validation=next(t for t in response.tool_calls if t['name']=='__final_response_validation__')
    assert validation['arguments']['failure_kind']=='GROUNDING'
    assert 'invented-call' not in response.evidence_tool_call_ids


def test_follow_up_receives_visible_history_without_old_evidence(monkeypatch):
    session_id=sid('history')
    run_advisor(monkeypatch,session_id,'Xem lịch, chỉ cần tên môn.',[valid_final('Chưa có buổi học hôm nay.')])
    run_advisor(monkeypatch,session_id,'Cho mình thêm phòng và giờ.',[valid_final()])
    assert 'chỉ cần tên môn' in FakeChatGemini.final_prompts[-1]
    assert 'Chưa có buổi học hôm nay' in FakeChatGemini.final_prompts[-1]
    assert 'tool_calls' not in FakeChatGemini.final_prompts[-1]
    assert 'result_blocks' not in FakeChatGemini.final_prompts[-1]


class FakeChatGemini:
    final_outputs = []
    final_prompts = []
    plan_outputs = []
    planner_prompts = []
    direct_invocations = 0

    def __init__(self, **_):
        pass

    async def ainvoke(self, messages):
        type(self).direct_invocations += 1
        raise AssertionError("Gemini không được trực tiếp thực thi tool trong planner-executor runtime")

    def with_structured_output(self, schema, method=None):
        assert method == ("json_schema" if schema.__name__ == "DialogueRoute" else "function_calling")
        outer = self

        if schema.__name__ == "DialogueRoute":
            class Router:
                async def ainvoke(self, messages):
                    value = outer.plan_outputs[0] if outer.plan_outputs else None
                    if isinstance(value, dict) and value.get("intent") == "CONVERSATION":
                        outer.plan_outputs.pop(0)
                        return {"intent":"CONVERSATION", "reply":value["reply"]}
                    if getattr(value, "intent", None) == "CONVERSATION":
                        outer.plan_outputs.pop(0)
                        return {"intent":"CONVERSATION", "reply":value.reply}
                    return {"intent":"BUSINESS", "reply":""}
            return Router()

        if schema.__name__ in {"ExecutionPlan", "ExecutionPlanProposal"}:
            class Planner:
                async def ainvoke(self, messages):
                    outer.planner_prompts.append(messages[-1].content)
                    value = outer.plan_outputs.pop(0)
                    if isinstance(value, Exception):
                        raise value
                    return value

            return Planner()

        class Finalizer:
            async def ainvoke(self, messages):
                outer.final_prompts.append(messages[-1].content)
                value = outer.final_outputs.pop(0)
                if isinstance(value, Exception):
                    raise value
                return value

        return Finalizer()


def valid_plan(tool="get_class_schedule", arguments=None, step_id="llm_call_schedule"):
    return {"steps": [{
        "id": step_id,
        "tool": tool,
        "arguments": arguments or {},
        "depends_on": [],
    }]}


def run_advisor(monkeypatch, session_id: str, question: str, outputs: list[dict], plans=None):
    FakeChatGemini.final_outputs = list(outputs)
    FakeChatGemini.final_prompts = []
    FakeChatGemini.plan_outputs = list(plans or [valid_plan()])
    FakeChatGemini.planner_prompts = []
    FakeChatGemini.direct_invocations = 0
    monkeypatch.setattr(advisor, "get_settings", lambda: SimpleNamespace(
        google_api_key="fake-key", gemini_model="fake-tool-model",
        gemini_tool_timeout_seconds=5, gemini_final_timeout_seconds=5,
    ))
    import langchain_google_genai

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeChatGemini)
    with db_session() as db:
        return asyncio.run(advisor.answer(question, None, db, session_id))


def valid_final(summary="Không có buổi học trong hôm nay."):
    return {
        "status": "OK", "intent": "schedule", "summary": summary,
        "sections": [], "missing_inputs": [], "actions": [],
        "evidence_tool_call_ids": ["llm_call_schedule"],
    }
