import asyncio
import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.agents import advisor, academic_tools
from app.agents.planner_runtime import ExecutionPlan, PlanFallback, PlanStep
from app.agents.session_store import session_store
from app.services.conversation_routing import DialogueRoute, compact_context, route_conversation
from tests.test_conversation_routing import FakeModel
from tests.test_rag_chat import FakeGemini, db_session, ready, settings


@pytest.mark.parametrize("fields", [
    {"search_queries": ["tìm nguồn"]}, {"source_urls": ["https://example.test/source"]},
    {"presentation": "IMAGES"}, {"source_mode": "OVERVIEW"},
])
def test_conversation_cannot_smuggle_a_business_request(fields):
    with pytest.raises(ValidationError):
        DialogueRoute(intent="CONVERSATION", reply="Mình đây", **fields)


@pytest.mark.parametrize("fields", [
    {"search_queries": [" "]}, {"search_queries": ["a"]},
    {"search_queries": ["a" * 501]}, {"search_queries": ["tra cứu"] * 5},
    {"source_urls": ["https://example.test"] * 5},
])
def test_semantic_request_has_bounded_queries_and_explicit_overview_scope(fields):
    with pytest.raises(ValidationError):
        DialogueRoute(intent="BUSINESS", **fields)


def test_overview_of_a_general_topic_searches_corpus_until_a_source_is_selected():
    route = DialogueRoute(intent="BUSINESS", search_queries=["Hướng dẫn thủ tục cho sinh viên mới"],
                          source_mode="OVERVIEW")
    assert route.source_mode == "SEARCH" and route.source_urls == []
    assert route.search_queries == ["Hướng dẫn thủ tục cho sinh viên mới"]


@pytest.mark.parametrize("fields", [
    {"search_queries": ["Nội dung quy định nhập học"]},
    {"source_urls": ["https://example.test/chosen"]},
])
def test_new_semantic_requests_default_to_text_without_inferring_image_intent(fields):
    assert DialogueRoute(intent="BUSINESS", **fields).presentation == "TEXT"
    assert DialogueRoute(intent="BUSINESS", presentation="IMAGES", **fields).presentation == "IMAGES"
    assert DialogueRoute(intent="BUSINESS").presentation == "AUTO"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,query", [
    ("OVERVIEW", "Tóm tắt cấu trúc và các mục chính của tài liệu"),
    ("SEARCH", "Điều kiện đăng ký nhập học được nêu trong tài liệu"),
])
async def test_flexible_source_tasks_preserve_real_url_and_semantic_query(mode, query):
    source = "https://example.test/policy"
    model = FakeModel({"intent": "BUSINESS", "search_queries": [query],
        "source_urls": [source + "/#section"], "source_mode": mode, "presentation": "TEXT"})
    route, _ = await route_conversation(model, f"{source}/\nGiải thích giúp tôi", [], 1)
    assert route.search_queries == [query] and route.source_urls == [source]
    assert route.source_mode == mode and route.presentation == "TEXT"
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_followup_can_select_a_visible_source_but_not_an_embedded_or_private_one():
    visible = "https://example.test/visible"
    hidden = "https://example.test/hidden"
    history = [{"role": "assistant", "content": {
        "summary": "Đã tìm được nguồn.",
        "sections": [{"title": "Nguồn", "items": [f"[Tài liệu]({visible})"], "content": hidden}],
        "tool_calls": [{"source_url": hidden}], "profile": {"website": hidden},
        "citations": [{"source_url": visible}],
    }}]
    compact = compact_context(history)
    assert compact[0]["content"]["source_urls"] == [visible]
    assert hidden not in json.dumps(compact)
    route, _ = await route_conversation(FakeModel({"intent": "BUSINESS",
        "source_urls": [visible], "search_queries": ["Tóm tắt tài liệu vừa mở"],
        "source_mode": "OVERVIEW", "presentation": "TEXT"}), "Tóm lại giúp tôi", history, 1)
    assert route.source_urls == [visible]
    with pytest.raises(ValueError, match="not supplied"):
        await route_conversation(FakeModel({"intent": "BUSINESS", "source_urls": [hidden]}),
                                 "Nội dung đó là gì?", history, 1)


@pytest.mark.asyncio
async def test_source_scope_cannot_be_invented():
    with pytest.raises(ValueError):
        await route_conversation(FakeModel({"intent": "BUSINESS", "source_urls": ["https://example.test/invented"]}),
            "Đọc https://example.test/chosen cho tôi", [], 1)


def test_visible_source_footer_survives_six_answer_sections():
    url = "https://example.test/source-footer"
    history = [{"role": "assistant", "content": {"sections": [
        *[{"title": f"Ý {i}", "content": "Diễn giải", "items": []} for i in range(6)],
        {"title": "Nguồn tài liệu", "content": "Nguồn đã lưu", "items": [url]},
    ]}}]
    context = compact_context(history)[0]["content"]
    assert len(context["section_titles"]) == 6
    assert context["source_urls"] == [url]


@pytest.mark.asyncio
async def test_url_mention_does_not_override_semantic_exclusion_or_new_topic():
    route, _ = await route_conversation(FakeModel({"intent": "BUSINESS",
        "search_queries": ["Mẫu đơn xin nghỉ học tạm thời"], "presentation": "IMAGES"}),
        "Đừng đọc https://example.test/old, tìm mẫu nghỉ tạm trong kho giúp tôi", [], 1)
    assert route.source_urls == []
    assert route.search_queries == ["Mẫu đơn xin nghỉ học tạm thời"]


@pytest.mark.asyncio
async def test_comparison_keeps_two_semantically_selected_supplied_sources():
    urls = ["https://example.test/one", "https://example.test/two"]
    route, _ = await route_conversation(FakeModel({"intent": "BUSINESS",
        "search_queries": ["Đối chiếu điều kiện nhập học giữa hai tài liệu"],
        "source_urls": urls, "presentation": "TEXT"}),
        f"So sánh {urls[0]} và {urls[1]} về điều kiện nhập học", [], 1)
    assert route.source_urls == urls


def test_queries_replace_noisy_searches_and_scope_every_source_fallback():
    request = DialogueRoute(intent="BUSINESS", search_queries=["Điều kiện nhập học", "Hồ sơ cần nộp"],
        source_urls=["https://example.test/chosen"], presentation="TEXT")
    plan = ExecutionPlan(steps=[
        PlanStep(id="source", tool="search_official_documents", arguments={"query": "ê link này có gì"},
            fallback=PlanFallback(tool="search_official_documents", arguments={"query": "broad unrelated"})),
        PlanStep(id="personal", tool="get_academic_status", arguments={"scope": "COURSES"},
            fallback=PlanFallback(tool="search_official_documents", arguments={"query": "Quy định"})),
    ])
    final = advisor._apply_semantic_source_request(plan, request)
    searches = [step for step in final.steps if step.tool == "search_official_documents"]
    assert [step.arguments["query"] for step in searches] == request.search_queries
    assert final.steps[0].id == "personal" and final.steps[0].arguments == {"scope": "COURSES"}
    for step in final.steps:
        if step.tool == "search_official_documents":
            assert step.arguments["source_urls"] == request.source_urls
        if step.fallback:
            assert step.fallback.arguments["source_urls"] == request.source_urls
    assert searches[0].fallback.arguments["query"] == request.search_queries[0]
    # Reapplying after a runtime/catalog fallback cannot broaden the source scope.
    assert advisor._apply_semantic_source_request(final, request) == final


def test_semantic_sources_are_added_when_a_personal_plan_omits_them():
    original = ExecutionPlan(steps=[PlanStep(id="status", tool="get_academic_status")])
    route = DialogueRoute(intent="BUSINESS", search_queries=["Chính sách học bổng cho sinh viên"], presentation="TEXT")
    final = advisor._apply_semantic_source_request(original, route)
    assert [step.tool for step in final.steps] == ["get_academic_status", "search_official_documents"]
    assert final.steps[-1].arguments["query"] == route.search_queries[0]
    assert advisor._apply_semantic_source_request(original, DialogueRoute(intent="BUSINESS")) == original


def test_semantic_form_query_does_not_discard_personal_tools_in_a_mixed_request():
    plan = ExecutionPlan(steps=[
        PlanStep(id="source", tool="search_official_documents", arguments={"query": "Mẫu đơn"}),
        PlanStep(id="status", tool="get_academic_status"),
    ])
    guarded = advisor._augment_execution_plan("Cho mẫu đơn và đối chiếu dữ liệu học tập của tôi",
        plan, semantic_sources=True)
    assert {step.tool for step in guarded.steps} == {"search_official_documents", "get_academic_status"}


def test_scope_without_a_query_cannot_disappear_from_the_plan():
    with pytest.raises(ValueError, match="omitted"):
        advisor._apply_semantic_source_request(
            ExecutionPlan(steps=[PlanStep(id="status", tool="get_academic_status")]),
            DialogueRoute(intent="BUSINESS", source_urls=["https://example.test/chosen"]))


def test_selected_source_search_cannot_fall_back_to_unscoped_rule_lookup():
    plan = ExecutionPlan(steps=[PlanStep(id="source", tool="search_official_documents",
        arguments={"query": "Điều kiện nhập học"},
        fallback=PlanFallback(tool="lookup_academic_rules"))])
    final = advisor._apply_semantic_source_request(plan,
        DialogueRoute(intent="BUSINESS", source_urls=["https://example.test/chosen"]))
    assert final.steps[0].fallback is None
    assert final.steps[0].arguments["source_urls"] == ["https://example.test/chosen"]


def test_merging_source_searches_preserves_mixed_dependencies_and_references():
    plan = ExecutionPlan(steps=[
        PlanStep(id="source-a", tool="search_official_documents", arguments={"query": "a"}),
        PlanStep(id="source-b", tool="search_official_documents", arguments={"query": "b"}),
        PlanStep(id="other", tool="get_academic_status", depends_on=["source-a", "source-b"],
            arguments={"context": {"$ref": "source-b.data.evidence"}},
            fallback=PlanFallback(tool="get_academic_status",
                arguments={"context": {"$ref": "source-b.output.data.evidence"}})),
    ])
    final = advisor._apply_semantic_source_request(plan,
        DialogueRoute(intent="BUSINESS", search_queries=["Một ý nguồn được diễn đạt lại"]))
    other = next(step for step in final.steps if step.id == "other")
    assert other.depends_on == ["source-a"]
    assert other.arguments == {"context": {"$ref": "source-a.data.evidence"}}
    assert other.fallback.arguments == {"context": {"$ref": "source-a.output.data.evidence"}}


def test_rewritten_source_search_preserves_upstream_dependencies():
    plan = ExecutionPlan(steps=[
        PlanStep(id="profile", tool="get_academic_status"),
        PlanStep(id="source", tool="search_official_documents", depends_on=["profile"],
            arguments={"query": "cũ", "program": {"$ref": "profile.data.program"}},
            fallback=PlanFallback(tool="search_official_documents",
                arguments={"query": "cũ", "program": {"$ref": "profile.data.program"}})),
    ])
    final = advisor._apply_semantic_source_request(plan,
        DialogueRoute(intent="BUSINESS", search_queries=["Điều kiện theo chương trình đang học"]))
    source = next(step for step in final.steps if step.id == "source")
    assert source.depends_on == ["profile"]
    assert source.arguments["program"] == {"$ref": "profile.data.program"}
    assert source.fallback.arguments["program"] == {"$ref": "profile.data.program"}


@pytest.mark.parametrize("indirect", [False, True])
def test_merging_source_queries_keeps_required_producers_without_self_reference(indirect):
    producer = "profile" if indirect else "source-b"
    steps = [PlanStep(id="source-a", tool="search_official_documents", depends_on=[producer],
        arguments={"query": "a", "program": {"$ref": producer + ".data.program"}}),
        PlanStep(id="source-b", tool="search_official_documents", arguments={"query": "b"})]
    if indirect:
        steps.append(PlanStep(id="profile", tool="get_academic_status", depends_on=["source-b"]))
    url = "https://example.test/selected"
    final = advisor._apply_semantic_source_request(ExecutionPlan(steps=steps),
        DialogueRoute(intent="BUSINESS", search_queries=["Tóm tắt nguồn đã chọn"],
            source_urls=[url], source_mode="OVERVIEW"))
    by_id = {step.id: step for step in final.steps}
    assert by_id["source-a"].depends_on == [producer]
    assert by_id["source-a"].arguments["program"] == {"$ref": producer + ".data.program"}
    assert "source-b" in by_id
    assert all(step.arguments["source_urls"] == [url] for step in final.steps
               if step.tool == "search_official_documents")


@pytest.mark.parametrize("planner_failure", [False, True])
@pytest.mark.parametrize("provider", ["gemini", "local"])
def test_advisor_keeps_semantic_url_scope_through_planner_recovery(monkeypatch, tmp_path, planner_failure, provider):
    store = ready(tmp_path)
    config = settings(store.path)
    monkeypatch.setattr(advisor, "get_settings", lambda: config)
    monkeypatch.setattr(academic_tools, "get_settings", lambda: config)
    with store.read_connection() as archive:
        source_url = archive.execute("SELECT source_url FROM knowledge_document_versions LIMIT 1").fetchone()[0]
    calls = []
    local_calls = []
    if provider == "local":
        from tests.local_router_helpers import install_local_source_route
        local_calls = install_local_source_route(monkeypatch, config,
            query="Điều kiện học bổng", indexes=[1])

    class Model(FakeGemini):
        def with_structured_output(self, schema, method=None):
            if schema.__name__ == "DialogueRoute":
                assert provider == "gemini", "Local router must not call Gemini to route or repair"
                return FakeModel({"intent": "BUSINESS", "search_queries": ["Điều kiện học bổng"],
                    "source_urls": [source_url], "presentation": "TEXT"})
            if schema.__name__ == "ExecutionPlanProposal":
                class Planner:
                    async def ainvoke(self, messages):
                        calls.append(messages)
                        if planner_failure:
                            raise RuntimeError("503 service unavailable")
                        return {"intent": "SOURCE_CONTENT", "steps": [{"id": "search",
                            "tool": "search_official_documents", "arguments": {"query": "unrelated"},
                            "fallback": {"tool": "search_official_documents", "arguments": {"query": "outside"}}}]}
                return Planner()
            return super().with_structured_output(schema, method)

    import langchain_google_genai
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", Model)
    monkeypatch.setattr(advisor, "_fallback_execution_plan", lambda *args: pytest.fail("No broad fallback"))
    from app.services import knowledge_navigation
    original_is_form, original_execute = knowledge_navigation.is_form_query, advisor.execute_tool
    planning = True

    def checked_is_form(*args):
        assert not planning, "Scoped source must skip template catalog and keyword augmentation"
        return original_is_form(*args)

    def execute(*args, **kwargs):
        nonlocal planning
        planning = False
        return original_execute(*args, **kwargs)

    monkeypatch.setattr(knowledge_navigation, "is_form_query", checked_is_form)
    monkeypatch.setattr(advisor, "execute_tool", execute)
    session_id = uuid4().hex
    with db_session() as db:
        response = asyncio.run(advisor.answer(f"{source_url}\nGiải thích nội dung giúp tôi", None, db, session_id))
    searches = [trace for trace in response.tool_calls if trace["name"] == "search_official_documents"]
    assert searches
    assert all(trace["arguments"]["source_urls"] == [source_url] for trace in searches)
    assert all(trace["arguments"]["query"] == "Điều kiện học bổng" for trace in searches)
    route_trace = next(trace for trace in response.tool_calls if trace["name"] == "__intent_route__")
    assert route_trace["output"]["data"]["source_urls"] == [source_url]
    assert route_trace["arguments"]["provider"] == provider
    if provider == "local":
        assert len(local_calls) == 1 and len(calls) == 1
        assert source_url in local_calls[0]["messages"][-1]["content"]
    assert source_url in calls[0][1].content
    session_store.delete(session_id)


def test_ordinary_text_presentation_does_not_create_a_source_request():
    route = DialogueRoute(intent='CONVERSATION', reply='Mình đây.', presentation='TEXT')
    assert route.presentation == 'AUTO'
    assert route.search_queries == [] and route.source_urls == []


def test_whole_source_comparison_reads_both_urls_once():
    route = DialogueRoute(intent='BUSINESS', source_mode='OVERVIEW',
        source_urls=['https://example.test/alpha', 'https://example.test/beta'],
        search_queries=['Nội dung tài liệu alpha', 'Nội dung tài liệu beta'])
    plan = advisor.ExecutionPlan(steps=[advisor.PlanStep(id='first', tool='search_official_documents',
        arguments={'query': 'Tài liệu alpha'}), advisor.PlanStep(id='second', tool='search_official_documents',
        arguments={'query': 'Tài liệu beta'})])
    result = advisor._apply_semantic_source_request(plan, route)
    assert len(result.steps) == 1
    assert result.steps[0].arguments['source_urls'] == route.source_urls
    assert result.steps[0].arguments['source_mode'] == 'OVERVIEW'
