import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict

from app.agents.planner_runtime import (ExecutionPlan, PlanStep, PlannerExecutor,
                                        materialize_execution_plan,
                                        verify_execution)


class NumberInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def definition(model=EmptyInput):
    return SimpleNamespace(input_model=model)


def trace(call_id, name, error=None):
    return {"call_id": call_id, "name": name, "error": error}


def test_plan_rejects_missing_dependencies_and_cycles():
    with pytest.raises(ValueError, match="không tồn tại"):
        ExecutionPlan(steps=[PlanStep(id="a", tool="one", depends_on=["missing"])])

    with pytest.raises(ValueError, match="cycle"):
        ExecutionPlan(steps=[
            PlanStep(id="a", tool="one", depends_on=["b"]),
            PlanStep(id="b", tool="two", depends_on=["a"]),
        ])


def test_plan_accepts_nested_json_strings_from_gemini_function_calling():
    plan = ExecutionPlan.model_validate({"steps": [{
        "id": "status",
        "tool": "get_academic_status",
        "arguments": '{"scope":"GPA"}',
        "depends_on": "[]",
    }]})

    assert plan.steps[0].arguments == {"scope": "GPA"}
    assert plan.steps[0].depends_on == []


def test_plan_materializes_restricted_gemini_wire_arguments():
    plan = materialize_execution_plan({"steps": [{
        "id": "goal",
        "tool": "check_graduation_progress",
        "arguments_json": '{"target":{"type":"GPA","gpa":3.2}}',
        "depends_on": [],
    }]})

    assert plan.steps[0].arguments == {"target": {"type": "GPA", "gpa": 3.2}}


def test_plan_rejects_malformed_wire_arguments():
    with pytest.raises(ValueError, match="arguments_json"):
        materialize_execution_plan({"steps": [{
            "id": "goal",
            "tool": "check_graduation_progress",
            "arguments_json": "{target:",
            "depends_on": [],
        }]})


def test_independent_steps_share_a_round_and_dependency_reads_working_memory():
    calls = []

    async def invoke(name, arguments, call_id):
        calls.append((name, arguments, call_id))
        await asyncio.sleep(0)
        if name == "first":
            result = {"status": "OK", "data": {"value": 3}}
        elif name == "second":
            result = {"status": "OK", "data": {"value": 4}}
        else:
            result = {"status": "OK", "data": {"sum": arguments["left"] + arguments["right"]}}
        return result, trace(call_id, name)

    plan = ExecutionPlan(steps=[
        PlanStep(id="step-1", tool="first"),
        PlanStep(id="step-2", tool="second"),
        PlanStep(
            id="step-3",
            tool="combine",
            arguments={
                "left": {"$ref": "step-1.data.value"},
                "right": {"$ref": "step-2.output.data.value"},
            },
            depends_on=["step-1", "step-2"],
        ),
    ])
    executor = PlannerExecutor(invoke, {
        "first": definition(), "second": definition(), "combine": definition(),
    })

    state = asyncio.run(executor.run(plan))

    assert state.rounds == [["step-1", "step-2"], ["step-3"]]
    assert state.working_memory["step-3"].output["data"]["sum"] == 7
    assert all(item.outcome == "usable" for item in state.working_memory.values())
    assert verify_execution(state).status == "VERIFIED"


def test_param_error_is_repaired_once_from_schema():
    seen = []

    async def invoke(name, arguments, call_id):
        seen.append(arguments)
        try:
            NumberInput.model_validate(arguments)
        except ValueError as exc:
            return (
                {"status": "INVALID_ARGUMENTS", "data": None, "missing_data": [str(exc)]},
                trace(call_id, name, {"type": "ValidationError", "message": str(exc)}),
            )
        return {"status": "OK", "data": {"value": arguments["value"]}}, trace(call_id, name)

    plan = ExecutionPlan(steps=[PlanStep(
        id="repair", tool="number", arguments={"value": "3,5", "invented": True}, max_retries=1,
    )])
    state = asyncio.run(PlannerExecutor(invoke, {"number": definition(NumberInput)}).run(plan))
    result = state.working_memory["repair"]

    assert seen == [{"value": "3,5", "invented": True}, {"value": 3.5}]
    assert result.outcome == "usable" and result.attempts == 2
    assert result.trace_call_ids == ["repair", "repair.retry-1"]


def test_errored_step_uses_declared_fallback():
    async def invoke(name, arguments, call_id):
        if name == "primary":
            return (
                {"status": "ERROR", "data": None},
                trace(call_id, name, {"type": "TimeoutError", "message": "timeout"}),
            )
        return {"status": "OK", "data": {"source": "fallback"}}, trace(call_id, name)

    plan = ExecutionPlan.model_validate({"steps": [{
        "id": "with-fallback",
        "tool": "primary",
        "max_retries": 0,
        "fallback": {"tool": "backup", "arguments": {}, "when": ["errored"]},
    }]})
    state = asyncio.run(PlannerExecutor(invoke, {
        "primary": definition(), "backup": definition(),
    }).run(plan))
    result = state.working_memory["with-fallback"]

    assert result.outcome == "usable"
    assert result.tool == "backup" and result.fallback_used is True
    assert result.trace_call_ids == ["with-fallback", "with-fallback.fallback"]


def test_unusable_dependency_blocks_child_and_failed_run_cannot_finalize():
    async def invoke(name, arguments, call_id):
        return (
            {"status": "ERROR", "data": None},
            trace(call_id, name, {"type": "RuntimeError", "message": "boom"}),
        )

    plan = ExecutionPlan(steps=[
        PlanStep(id="root", tool="broken", max_retries=0),
        PlanStep(id="child", tool="never", depends_on=["root"]),
    ])
    state = asyncio.run(PlannerExecutor(invoke, {
        "broken": definition(), "never": definition(),
    }).run(plan))
    report = verify_execution(state)

    assert state.working_memory["root"].outcome == "errored"
    assert state.working_memory["child"].state == "blocked"
    assert report.status == "FAILED" and report.can_finalize is False


def test_all_empty_evidence_uses_deterministic_renderer_instead_of_finalizer():
    async def invoke(name, arguments, call_id):
        return (
            {"status": "NEEDS_INPUT", "data": None, "missing_data": ["Cần bảng điểm"]},
            trace(call_id, name),
        )

    plan = ExecutionPlan(steps=[PlanStep(id="empty", tool="status")])
    state = asyncio.run(PlannerExecutor(invoke, {"status": definition()}).run(plan))
    report = verify_execution(state)

    assert report.status == "PARTIAL"
    assert report.missing_data == ["Cần bảng điểm"]
    assert report.can_finalize is False


@pytest.mark.parametrize('references', [[], [{'source_url': 'https://school.example/doc'}]])
def test_empty_fallback_preserves_unreviewed_reference_evidence(references):
    from app.agents.planner_runtime import PlanFallback
    calls = []
    async def invoke(name, arguments, call_id):
        calls.append(name)
        result = {'status': 'NEEDS_REVIEW', 'data': None, 'reference_links': references}
        return result, trace(call_id, name)
    plan = ExecutionPlan(steps=[PlanStep(id='source', tool='search',
        fallback=PlanFallback(tool='alternative', when=['empty']))])
    executor = PlannerExecutor(invoke, {'search': definition(), 'alternative': definition()})
    state = asyncio.run(executor.run(plan))
    assert calls == (['search'] if references else ['search', 'alternative'])
    assert verify_execution(state).status != 'VERIFIED'
