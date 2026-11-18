"""Offline regression cases use invented subjects and non-positional task IDs."""
import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents.planner_runtime import DocumentTaskContext, ExecutionPlan, ExecutionPlanProposal, PlanStep, PlannerExecutor, verify_execution
from app.services.router_dispatch import compile_document_plan, dispatch_route
from app.services.router_plan import validate_plan


def task(task_id, kind="CONTENT", request="Archive cabinet access", **updates):
    return dict(id=task_id, kind=kind, request=request, selected_source_indexes=[],
                scope="SPECIFIC_QUESTION", catalog_request=None, depends_on_task_ids=[]) | updates


def compile_tasks(tasks, sources=()):
    plan = validate_plan(dict(version=2, tasks=tasks, clarifications=[], conversation_reply=""), list(sources))
    compiled = compile_document_plan(plan, list(sources))
    assert compiled is not None, "A document DAG must remain executable or explicitly pending"
    return compiled


def references(*urls, status="NEEDS_REVIEW", version=17):
    return dict(status=status, data=None, reference_links=[dict(
        source_url=url, version_id=version, chunk_id=f"part-{index}", title="Cabinet handbook",
        excerpt="Synthetic archive guidance") for index, url in enumerate(urls)])


def verified(*urls):
    return dict(status="OK", data=dict(citation_report=dict(status="VERIFIED"), evidence=[dict(
        citation=dict(source_url=url, document_version_id=17, chunk_id=f"p-{index}"))
        for index, url in enumerate(urls)]))


def catalog(*urls):
    return dict(status="OK", data=dict(groups=[], group="DOCUMENTS", query="cabinet", total_entries=len(urls),
        total=len(urls), page=1, page_size=10, pages=1, items=[dict(item_id=f"item-{index}",
        title=f"Cabinet handbook {index}", kind="DOCUMENT", group="DOCUMENTS", source_url=url)
        for index, url in enumerate(urls)]))


def run(plan, outputs):
    calls = []

    async def invoke(name, arguments, call_id):
        calls.append((call_id, arguments))
        return outputs.get(call_id, dict(status="UNKNOWN", data=None)), dict(call_id=call_id, name=name, error=None)

    definitions = {step.tool: SimpleNamespace(input_model=None) for step in plan.steps}
    state = asyncio.run(PlannerExecutor(invoke, definitions).run(plan))
    return state, calls


def test_explicit_source_dependency_retains_order_query_and_scope():
    urls = [dict(index=1, url="https://archive.example/cabinet"), dict(index=2, url="https://archive.example/forms")]
    child = task("detail.Z", request="May guests use cabinet C?", selected_source_indexes=[1], depends_on_task_ids=["lookup-8"])
    root = task("lookup-8", "LINK", selected_source_indexes=[2])
    plan = compile_tasks([child, root], urls)
    assert plan.steps[0].depends_on == ["lookup-8"]
    state, calls = run(plan, {"lookup-8": verified(urls[1]["url"])})
    assert state.rounds == [["lookup-8"], ["detail.Z"]]
    assert calls[1][1]["source_urls"] == [urls[0]["url"]]
    assert calls[1][1]["source_mode"] == "SEARCH"
    assert calls[1][1]["query"] == child["request"]


@pytest.mark.parametrize("upstream", [references("https://archive.example/cabinet", "https://archive.example/cabinet"),
    verified("https://archive.example/cabinet", "https://archive.example/cabinet"), catalog("https://archive.example/cabinet")])
def test_whole_document_uses_only_unique_structured_source(upstream):
    child = task("all.K", request="Read all of the selected handbook", scope="WHOLE_DOCUMENT", depends_on_task_ids=["discover-9"])
    parent = task("discover-9", "LINK")
    if isinstance(upstream.get("data"), dict) and "items" in upstream["data"]:
        parent = task("discover-9", "CATALOG", catalog_request=dict(group="DOCUMENTS", query="cabinet", page=1, page_size=10))
    plan = compile_tasks([child, parent])
    state, calls = run(plan, {"discover-9": upstream})
    assert [call[0] for call in calls] == ["discover-9", "all.K"]
    assert calls[1][1]["source_urls"] == ["https://archive.example/cabinet"]
    assert calls[1][1]["source_mode"] == "OVERVIEW"
    assert calls[1][1]["query"] == child["request"]
    assert state.working_memory["discover-9"].output == upstream


@pytest.mark.parametrize("upstream", [references(), references("https://archive.example/one", "https://archive.example/two"),
    catalog("https://archive.example/one", "https://archive.example/one"),
    dict(status="UNKNOWN", data=None, provenance=["https://archive.example/invented"]),
    dict(status="ERROR", data=None), references("javascript:alert(1)"),
    dict(status="OK", data=dict(topic="https://archive.example/injected")),
    dict(status="NEEDS_REVIEW", data=None, reference_links=[dict(source_url="https://archive.example/missing-version")])])
def test_unresolved_whole_document_never_retrieves_or_guesses_first(upstream):
    plan = compile_tasks([task("parent-7", "LINK"), task("whole.X", scope="WHOLE_DOCUMENT", depends_on_task_ids=["parent-7"])])
    state, calls = run(plan, {"parent-7": upstream})
    child = state.working_memory["whole.X"]
    assert [call[0] for call in calls] == ["parent-7"]
    assert child.state == "blocked" and child.output["status"] == "NEEDS_INPUT"
    assert child.attempts == 0
    assert verify_execution(state).status != "VERIFIED"


def test_different_versions_of_one_url_are_ambiguous():
    output = references("https://archive.example/cabinet", "https://archive.example/cabinet")
    output["reference_links"][1]["version_id"] = 18
    plan = compile_tasks([task("discover.3", "LINK"), task("all-4", scope="WHOLE_DOCUMENT", depends_on_task_ids=["discover.3"])])
    state, calls = run(plan, {"discover.3": output})
    assert len(calls) == 1 and state.working_memory["all-4"].output["status"] == "NEEDS_INPUT"


@pytest.mark.parametrize("task_request", ["Find other archive manuals", "Show the first item from that list", "Preview the named cabinet form"])
def test_specific_dependency_without_structured_binding_preserves_empty_scope_and_waits(task_request):
    plan = compile_tasks([task("source.J", "LINK"), task("follow-6", request=task_request, depends_on_task_ids=["source.J"])])
    assert plan.steps[1].arguments["source_urls"] == []
    assert plan.steps[1].arguments["query"] == task_request
    state, calls = run(plan, {"source.J": verified("https://archive.example/cabinet")})
    child = state.working_memory["follow-6"]
    assert len(calls) == 1 and child.state == "blocked"
    assert child.output["status"] == "NEEDS_REVIEW"
    assert child.depends_on == ["source.J"]


def test_pending_branch_does_not_prevent_independent_ready_work():
    plan = compile_tasks([task("pending-2", depends_on_task_ids=["source.M"]), task("independent.7", "FORM"), task("source.M", "LINK")])
    state, calls = run(plan, {"source.M": references("https://archive.example/cabinet")})
    assert state.rounds == [["independent.7", "source.M"], ["pending-2"]]
    assert {call[0] for call in calls} == {"independent.7", "source.M"}
    assert next(args for name, args in calls if name == "independent.7")["source_urls"] == []


def test_static_catalog_can_follow_ordered_task_without_inheriting_source():
    request = dict(group="DOCUMENTS", query="cabinet", page=2, page_size=4)
    plan = compile_tasks([task("catalog.Q", "CATALOG", depends_on_task_ids=["source-3"], catalog_request=request), task("source-3", "LINK")])
    state, calls = run(plan, {"source-3": verified("https://archive.example/cabinet")})
    assert state.rounds == [["source-3"], ["catalog.Q"]]
    assert calls[1][1] == request


def test_multiple_upstream_sources_are_not_ranked_or_combined():
    plan = compile_tasks([task("source-B", "LINK"), task("source-A", "LINK"),
        task("all-9", scope="WHOLE_DOCUMENT", depends_on_task_ids=["source-A", "source-B"])])
    state, calls = run(plan, {"source-A": verified("https://archive.example/a"), "source-B": verified("https://archive.example/b")})
    assert len(calls) == 2 and state.working_memory["all-9"].state == "blocked"


def test_records_clarifications_and_mixed_conversation_still_use_existing_path():
    for update in [dict(tasks=[task("record", "RECORDS")]), dict(clarifications=[dict(question="Which archive?", blocked_task_ids=["a"])]),
                   dict(conversation_reply="A separate requested explanation")]:
        wire = dict(version=2, tasks=[task("a")], clarifications=[], conversation_reply="") | update
        assert compile_document_plan(validate_plan(wire, []), []) is None


@pytest.mark.parametrize("fields", [dict(tool="get_class_schedule"), dict(depends_on=[]),
    dict(arguments=dict(query="Cabinet guide", source_urls=["https://archive.example/cabinet"], source_mode="OVERVIEW")),
    dict(arguments=dict(query="Cabinet guide", source_urls=[], source_mode="SEARCH"))])
def test_internal_binding_is_allowlisted_and_cannot_replace_explicit_scope(fields):
    data = dict(id="scope.Q", tool="search_official_documents", depends_on=["parent.Y"],
        arguments=dict(query="Cabinet guide", source_urls=[], source_mode="OVERVIEW"),
        document_context=DocumentTaskContext(request="Read the cabinet handbook", binding="UNIQUE_UPSTREAM_SOURCE")) | fields
    with pytest.raises(ValueError):
        PlanStep.model_validate(data)


def test_model_proposal_schema_does_not_expose_python_binding_metadata():
    assert "document_context" not in str(ExecutionPlanProposal.model_json_schema())
    from app.services.local_router import system_prompt
    import hashlib
    assert hashlib.sha256(system_prompt().encode()).hexdigest().startswith("f9ef4c6f7715")


def test_catalog_request_text_and_directed_edges_survive_roundtrip():
    original_request = "List synthetic cabinet manuals. " * 25
    plan = compile_tasks([task("catalog-X", "CATALOG", request=original_request,
        catalog_request=dict(group="DOCUMENTS", query="cabinet", page=1, page_size=10), depends_on_task_ids=["start.A"]),
        task("start.A", "LINK")])
    restored = ExecutionPlan.model_validate(plan.model_dump(mode="json"))
    assert restored.steps[0].document_context.request == original_request.strip()
    assert restored.steps[0].depends_on == ["start.A"]


@pytest.mark.parametrize("catalog_only,whole,explicit", [(True, False, False), (True, True, False),
    (False, False, False), (False, True, False), (False, False, True)])
def test_advisor_keeps_pending_work_and_cannot_bypass_via_catalog_or_document_retry(monkeypatch, tmp_path, catalog_only, whole, explicit):
    from app.agents import advisor
    from app.agents.session_store import session_store
    from app.services import local_router
    from tests.test_rag_chat import db_session, settings
    import langchain_google_genai

    config = SimpleNamespace(**(vars(settings(tmp_path / "not-read.sqlite3")) | dict(
        dialogue_router_provider="local", local_router_model="offline", local_router_url="http://offline.invalid",
        local_router_timeout_seconds=1, local_router_python_dispatch=True)))
    monkeypatch.setattr(advisor, "get_settings", lambda: config)
    monkeypatch.setattr(session_store, "_sessions", {})
    monkeypatch.setattr(session_store, "persistence", None)

    class Model:
        def with_structured_output(self, *args, **kwargs):
            raise AssertionError("Pending dependency must not invoke planner, finalizer or retry")

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", lambda **kwargs: Model())
    parent = task("discover.H", "CATALOG" if catalog_only else "LINK")
    if catalog_only:
        parent["catalog_request"] = dict(group="DOCUMENTS", query="cabinet", page=1, page_size=10)
    child = task("follow-1", request="Use the requested result", depends_on_task_ids=["discover.H"],
        scope="WHOLE_DOCUMENT" if whole else "SPECIFIC_QUESTION")
    sources = [dict(index=1, url="https://archive.example/explicit")] if explicit else []
    if explicit:
        child["selected_source_indexes"] = [1]
    tasks = [child, parent]

    async def route(*args, **kwargs):
        wire = dict(version=2, tasks=tasks, clarifications=[], conversation_reply="")
        parsed = validate_plan(wire, sources)
        compiled = compile_document_plan(parsed, sources)
        assert compiled is not None
        return dispatch_route(parsed, sources), dict(input_characters=1, duration_ms=1, attempts=1,
            attempt_results=[], requires_planner=False, _execution_plan=compiled.model_dump(mode="json"))

    monkeypatch.setattr(local_router, "route_local_conversation", route)
    calls = []

    def execute(**kwargs):
        calls.append(kwargs["call_id"])
        output = catalog("https://archive.example/a", "https://archive.example/b") if catalog_only else references(
            "https://archive.example/a", "https://archive.example/b")
        trace = dict(name=kwargs["name"], call_id=kwargs["call_id"], request_id=kwargs["request_id"],
            arguments=kwargs["arguments"], output=output, error=None, duration_ms=0)
        session_store.add_trace(kwargs["session_id"], trace)
        return output, trace

    monkeypatch.setattr(advisor, "execute_tool", execute)
    with db_session() as db:
        result = asyncio.run(advisor.answer("Use the archive result, preserving each requested action", None, db, uuid4().hex))
    assert calls == ["discover.H"]
    assert result.status == ("NEEDS_INPUT" if whole else "UNKNOWN")
    assert len(result.execution_plan) == 2 and result.working_memory["follow-1"]["state"] == "blocked"
    assert result.result_blocks and result.result_blocks[0].tool_call_id == "discover.H"
    assert any(child["request"] in section.items for section in result.sections)
    if not whole:
        assert not any("Use the requested result" in item for item in result.missing_inputs)
