import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.agents import academic_tools, advisor
from app.agents.session_store import session_store
from app.core.database import Base
from app.services.knowledge_store import KnowledgeStore
from app.services.tuition import TuitionRateRegistration, register_tuition_rate
from tests.test_knowledge_retrieval import ready

LEGACY_TRANSCRIPT = [{"course_code": "ABC101", "course_name": "Môn A", "credits": 3.0, "score_10": 8.0,
                      "grade_point": 4.0, "letter_grade": "A", "requirement_group": None, "equivalent_course": None}]


def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return Session(engine)


def settings(path: Path, *, mode="lexical"):
    return SimpleNamespace(
        knowledge_rag_path=path, knowledge_retrieval_mode=mode,
        knowledge_embedding_model_path=None, knowledge_embedding_model_id=None,
        knowledge_embedding_max_tokens=128, knowledge_reranker_model_path=None,
        google_api_key="fake-key", gemini_model="fake", gemini_tool_timeout_seconds=5,
        gemini_final_timeout_seconds=5,
    )


def tuition_ready(tmp_path: Path) -> KnowledgeStore:
    store = ready(tmp_path)
    with store.read_connection() as db:
        chunk_id = db.execute(
            "SELECT id FROM knowledge_chunks WHERE version_id=1 AND level='CHILD' LIMIT 1"
        ).fetchone()[0]
    register_tuition_rate(store, TuitionRateRegistration(
        program="CNTT", cohort="K70", effective_from="2020-01-01", unit_price=Decimal("650000"),
        source_document_version_id=1, source_chunk_id=chunk_id, actor="reviewer", note="Đã kiểm toán đơn giá",
    ))
    return store


def test_search_document_tool_returns_parent_citation_only_after_verifier(monkeypatch, tmp_path):
    store = ready(tmp_path)
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query="học bổng"))

    assert output["status"] == "OK"
    evidence = output["data"]["evidence"][0]
    assert output["data"]["citation_report"]["status"] == "VERIFIED"
    assert evidence["citation"]["chunk_id"] != evidence["retrieval_chunk_id"]
    assert evidence["citation"]["excerpt"] == evidence["parent_context"]
    assert "bm25" in evidence["citation"]["retrieval_scores"]


def test_search_keeps_unreviewed_or_missing_archive_unknown(monkeypatch, tmp_path):
    missing = tmp_path / "absent.sqlite3"
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(missing))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query="học bổng"))
    assert output["status"] == "UNKNOWN"

    review_root = tmp_path / "review"
    review_root.mkdir()
    store = ready(review_root)
    store.review_metadata(1, verification_status="NEEDS_REVIEW", document_type="POLICY", scope="GLOBAL",
                          effective_from="2020-01-01", note="chưa đối chiếu", actor="admin")
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query="học bổng"))
    assert output["status"] == "UNKNOWN"
    assert "NEEDS_REVIEW" in " ".join(output["missing_data"])


def test_empty_eligible_scope_is_not_mislabelled_as_vector_fallback(monkeypatch, tmp_path):
    store = ready(tmp_path)
    configured = vars(settings(store.path)) | {
        "knowledge_retrieval_mode": "vector", "knowledge_embedding_model_path": tmp_path / "local-model",
    }
    monkeypatch.setattr(academic_tools, "get_settings", lambda: SimpleNamespace(**configured))
    monkeypatch.setattr(academic_tools, "_local_embedder", lambda *_args, **_kwargs: object())
    mode, rows, warnings = academic_tools._retrieve_official_documents(
        store, academic_tools.OfficialDocumentSearchInput(query="học bổng", document_types=["FORM"]),
    )
    assert (mode, rows, warnings) == ("VECTOR", [], [])


def test_calculate_tuition_only_accepts_scope_credits_and_date(monkeypatch, tmp_path):
    store = tuition_ready(tmp_path)
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(store.path))
    assert "unit_price" not in academic_tools.TuitionEstimateToolInput.model_json_schema()["properties"]
    missing = academic_tools.calculate_tuition(None, academic_tools.TuitionEstimateToolInput())
    assert missing["status"] == "NEEDS_INPUT" and set(missing["missing_data"]) >= {"program", "cohort", "credits", "effective_on"}

    output = academic_tools.calculate_tuition(None, academic_tools.TuitionEstimateToolInput(
        program="CNTT", cohort="K70", credits=Decimal("3"), effective_on="2026-10-01",
    ))
    assert output["status"] == "OK"
    assert output["data"]["total"] == "1950000"
    assert output["data"]["citation_report"]["status"] == "VERIFIED"


class FakeGemini:
    plan = None
    final_calls = 0
    planner_calls = 0

    def __init__(self, **_):
        pass

    def with_structured_output(self, schema, method=None):
        assert method == ("json_schema" if schema.__name__ == "DialogueRoute" else "function_calling")
        if schema.__name__ == "DialogueRoute":
            class Router:
                async def ainvoke(self, _messages):
                    return {"intent": "BUSINESS"}
            return Router()
        if schema.__name__ in {"ExecutionPlan", "ExecutionPlanProposal"}:
            class Planner:
                async def ainvoke(self, _messages):
                    FakeGemini.planner_calls += 1
                    return FakeGemini.plan
            return Planner()

        class Finalizer:
            async def ainvoke(self, _messages):
                FakeGemini.final_calls += 1
                return {"status": "OK", "intent": "forged", "summary": "Bịa đặt hạn nộp và URL giả",
                        "sections": [], "missing_inputs": [], "actions": [], "evidence_tool_call_ids": []}
        return Finalizer()


def test_rag_chat_bypasses_forged_finalizer_and_keeps_mixed_tool_blocks(monkeypatch, tmp_path):
    store = ready(tmp_path)
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(store.path))
    monkeypatch.setattr(advisor, "get_settings", lambda: settings(store.path))
    import langchain_google_genai
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeGemini)
    FakeGemini.plan = {"steps": [
        {"id": "documents", "tool": "search_official_documents", "arguments": {"query": "học bổng"}, "depends_on": []},
        {"id": "status", "tool": "get_academic_status", "arguments": {}, "depends_on": []},
    ]}
    FakeGemini.final_calls = FakeGemini.planner_calls = 0
    session_id = "rag-" + uuid4().hex
    session_store.replace_transcript(session_id, LEGACY_TRANSCRIPT)
    with db_session() as db:
        response = asyncio.run(advisor.answer("Học bổng và GPA của tôi?", None, db, session_id))

    assert FakeGemini.final_calls == 0
    assert response.citations and response.citations[0].excerpt in " ".join(section.content for section in response.sections)
    assert "Bịa đặt" not in response.summary
    assert {block.tool_name for block in response.result_blocks} == {"search_official_documents", "get_academic_status"}
    assert any(block.type == "table" for block in response.presentation_blocks)
    session_store.delete(session_id)


def test_tuition_chat_bypasses_finalizer_and_keeps_academic_result(monkeypatch, tmp_path):
    store = tuition_ready(tmp_path)
    monkeypatch.setattr(academic_tools, "get_settings", lambda: settings(store.path))
    monkeypatch.setattr(advisor, "get_settings", lambda: settings(store.path))
    import langchain_google_genai
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeGemini)
    FakeGemini.plan = {"steps": [
        {"id": "tuition", "tool": "calculate_tuition", "arguments": {
            "program": "CNTT", "cohort": "K70", "credits": 3, "effective_on": "2026-10-01",
        }, "depends_on": []},
        {"id": "status", "tool": "get_academic_status", "arguments": {}, "depends_on": []},
    ]}
    FakeGemini.final_calls = FakeGemini.planner_calls = 0
    session_id = "tuition-" + uuid4().hex
    session_store.replace_transcript(session_id, LEGACY_TRANSCRIPT)
    with db_session() as db:
        response = asyncio.run(advisor.answer("Tính học phí 3 tín và GPA của tôi", None, db, session_id))

    assert FakeGemini.final_calls == 0
    assert {block.tool_name for block in response.result_blocks} == {"calculate_tuition", "get_academic_status"}
    assert any(citation.document_title == "Học bổng" for citation in response.citations)
    assert any(block.title == "Ước tính học phí" and block.type == "metrics"
               for block in response.presentation_blocks)
    assert "1,950,000 VND" in " ".join(section.content for section in response.sections)
    session_store.delete(session_id)


def test_non_ok_search_trace_cannot_render_retained_forged_evidence():
    trace = {
        "call_id": "bad-doc", "name": "search_official_documents", "arguments": {},
        "output": {"status": "UNKNOWN", "data": {
            "citation_report": {"status": "VERIFIED"}, "evidence": [{"citation": {
                "chunk_id": "x", "document_id": "document", "document_version_id": 1,
                "document_title": "Nguồn giả", "excerpt": "Nội dung giả", "source_url": "https://evil.example",
                "verification_status": "VERIFIED", "retrieval_scores": {},
            }}],
        }},
    }
    response = advisor._deterministic_response("trace-guard", "req-trace-guard", [trace])
    assert response.citations == []
    assert not any(section.title == "Nguồn giả" for section in response.sections)


def test_tuition_intent_does_not_treat_payment_procedure_as_a_calculation():
    procedure = advisor._normalized_text("Đóng học phí ở đâu và khi nào?")
    assert advisor._asks_for_tuition_estimate(procedure) is False
    assert [step.tool for step in advisor._fallback_execution_plan("Đóng học phí ở đâu và khi nào?").steps] == [
        "search_official_documents"
    ]
    assert advisor._asks_for_tuition_estimate(advisor._normalized_text("Tính tổng học phí cho 18 tín chỉ")) is True


def test_tuition_guard_keeps_valid_scoped_calculation_without_spurious_document_search():
    plan = advisor._augment_execution_plan(
        "Tính học phí 18 tín chỉ",
        advisor.ExecutionPlan(steps=[advisor.PlanStep(
            id="tuition", tool="calculate_tuition", arguments={
                "program": "CNTT", "cohort": "K70", "credits": 18, "effective_on": "2026-10-01",
            },
        )]),
    )
    assert [step.tool for step in plan.steps] == ["calculate_tuition"]


def test_form_request_drops_unrelated_planner_steps_and_keeps_document_searches():
    plan = advisor.ExecutionPlan(steps=[
        advisor.PlanStep(id='form', tool='search_official_documents', arguments={
            'query': 'mẫu đơn xin hủy học phần tự chọn không đạt',
        }),
        advisor.PlanStep(id='gpa', tool='check_graduation_progress', arguments={}),
    ])
    augmented = advisor._augment_execution_plan(
        'Cho em mẫu đơn xin hủy học phần tự chọn không đạt', plan,
    )
    assert [step.tool for step in augmented.steps] == ['search_official_documents']
    assert augmented.steps[0].arguments == {
        'query': 'mẫu đơn xin hủy học phần tự chọn không đạt',
    }


def test_gdqpan_course_list_drops_unrelated_academic_status_step():
    query = 'GDQPAN gồm 4 học phần bắt buộc à, là những học phần nào?'
    plan = advisor.ExecutionPlan(steps=[
        advisor.PlanStep(id='rules', tool='lookup_academic_rules', arguments={}),
        advisor.PlanStep(id='documents', tool='search_official_documents', arguments={
            'query': 'các học phần GDQPAN',
        }),
    ])
    augmented = advisor._augment_execution_plan(query, plan)
    assert [step.tool for step in augmented.steps] == ['search_official_documents']
    assert augmented.steps[0].arguments == {'query': query}


def test_document_list_guard_is_subject_agnostic():
    query = 'Quy định học bổng gồm những nhóm đối tượng nào?'
    plan = advisor.ExecutionPlan(steps=[
        advisor.PlanStep(id='status', tool='get_academic_status', arguments={}),
        advisor.PlanStep(id='documents', tool='search_official_documents', arguments={
            'query': 'nhóm đối tượng học bổng',
        }),
    ])
    augmented = advisor._augment_execution_plan(query, plan)
    assert [step.tool for step in augmented.steps] == ['search_official_documents']
    assert augmented.steps[0].arguments == {'query': query}


def test_personal_course_list_keeps_planner_academic_steps():
    query = 'Các học phần nào trong bảng điểm của em còn thiếu?'
    plan = advisor.ExecutionPlan(steps=[
        advisor.PlanStep(id='status', tool='get_academic_status', arguments={}),
        advisor.PlanStep(id='documents', tool='search_official_documents', arguments={
            'query': 'các học phần còn thiếu',
        }),
    ])
    augmented = advisor._augment_execution_plan(query, plan)
    assert [step.tool for step in augmented.steps] == [
        'get_academic_status', 'search_official_documents',
    ]


def test_gdqpan_course_list_renders_only_the_best_document_source():
    query = 'GDQPAN gồm 4 học phần bắt buộc à, là những học phần nào?'
    def source(version_id, title, source_url, excerpt):
        return {
            'version_id': version_id, 'title': title, 'source_url': source_url,
            'chunk_id': f'chunk-{version_id}', 'excerpt': excerpt,
            'embedded_urls': [], 'retrieval_scores': {},
            'metadata': {'kind': 'ARTICLE'}, 'navigation_links': [],
        }
    output = {
        'status': 'NEEDS_REVIEW', 'data': None,
        'reference_links': [
            source(1, 'Quy định về môn học GDQPAN trong trường đại học',
                   'https://dtdh.hnue.edu.vn/1013/3181',
                   'Học phần 1: Đường lối quốc phòng và An ninh. Học phần 2: Công tác quốc phòng và an ninh.'),
            source(2, 'Quy trình tiếp nhận và xử lí nguyện vọng của sinh viên',
                   'https://dtdh.hnue.edu.vn/1013/3172',
                   'Chuyển điểm, miễn học Giáo dục quốc phòng – an ninh.'),
        ],
    }
    response = advisor._deterministic_response('test', 'test', [{
        'call_id': 'documents', 'name': 'search_official_documents',
        'arguments': {'query': query}, 'output': output,
    }])
    titles = [section.title for section in response.sections]
    assert 'Quy định về môn học GDQPAN trong trường đại học' in titles
    assert 'Quy trình tiếp nhận và xử lí nguyện vọng của sinh viên' not in titles
