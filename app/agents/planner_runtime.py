from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


StepOutcome = Literal["usable", "empty", "param_error", "errored"]


def _parse_json_container(value: Any, expected_type: type):
    if not isinstance(value, str):
        return value
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    return parsed if isinstance(parsed, expected_type) else value


class PlanFallback(BaseModel):
    """A bounded alternative selected by the planner but gated by Python."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(min_length=1, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    when: list[StepOutcome] = Field(
        default_factory=lambda: ["param_error", "errored"],
        min_length=1,
        max_length=4,
    )

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_json_arguments(cls, value):
        return _parse_json_container(value, dict)


class DocumentTaskContext(BaseModel):
    """Python dispatch metadata, absent from every model-facing plan schema.

    A dependency does not select a source. Only an unselected OVERVIEW has a
    structural source requirement that the frozen router contract can express.
    """
    model_config = ConfigDict(extra="forbid")

    request: str = Field(min_length=2, max_length=2000)
    binding: Literal["UNIQUE_UPSTREAM_SOURCE", "UNRESOLVED"] | None = None


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    tool: str = Field(min_length=1, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list, max_length=12)
    purpose: str = Field(default="", max_length=300)
    max_retries: int = Field(default=1, ge=0, le=2)
    fallback: PlanFallback | None = None
    document_context: DocumentTaskContext | None = None

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_json_arguments(cls, value):
        # Gemini function calling may serialize this nested free-form object a
        # second time even though the outer structured response is valid JSON.
        return _parse_json_container(value, dict)

    @field_validator("depends_on", mode="before")
    @classmethod
    def parse_json_dependencies(cls, value):
        return _parse_json_container(value, list)

    @model_validator(mode="after")
    def dependency_is_not_self_or_duplicated(self):
        if self.id in self.depends_on:
            raise ValueError(f"Bước {self.id} không được phụ thuộc chính nó")
        if len(self.depends_on) != len(set(self.depends_on)):
            raise ValueError(f"Bước {self.id} có depends_on trùng lặp")
        if self.document_context is not None:
            if self.tool not in {"search_official_documents", "list_knowledge_catalog"}:
                raise ValueError("Document context chỉ dùng cho tool tài liệu/danh mục")
            binding = self.document_context.binding
            if binding is not None:
                if (self.tool != "search_official_documents" or not self.depends_on
                        or self.arguments.get("source_urls") != [] or self.fallback is not None):
                    raise ValueError("Document binding cần dependency, chưa chọn nguồn và không có fallback")
                expected_mode = "OVERVIEW" if binding == "UNIQUE_UPSTREAM_SOURCE" else "SEARCH"
                if self.arguments.get("source_mode") != expected_mode:
                    raise ValueError("Document binding không khớp source_mode")
        return self


class ExecutionPlan(BaseModel):
    """Gemini may propose this structure; Python owns validation and execution."""

    model_config = ConfigDict(extra="forbid")

    steps: list[PlanStep] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def is_a_valid_dag(self):
        by_id = {step.id: step for step in self.steps}
        if len(by_id) != len(self.steps):
            raise ValueError("Mỗi plan step phải có id duy nhất")
        for step in self.steps:
            missing = [dependency for dependency in step.depends_on if dependency not in by_id]
            if missing:
                raise ValueError(f"Bước {step.id} phụ thuộc step không tồn tại: {', '.join(missing)}")

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError("Execution plan có dependency cycle")
            if step_id in visited:
                return
            visiting.add(step_id)
            for dependency in by_id[step_id].depends_on:
                visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in by_id:
            visit(step_id)
        return self


class PlanFallbackProposal(BaseModel):
    """LLM-facing fallback without a free-form object in the function schema."""

    model_config = ConfigDict(extra="ignore")

    tool: str = Field(min_length=1, max_length=120)
    arguments_json: str = Field(
        default="{}",
        max_length=20_000,
        description="A strict JSON object string containing the fallback tool arguments",
    )
    when: list[StepOutcome] = Field(
        default_factory=lambda: ["param_error", "errored"],
        min_length=1,
        max_length=4,
    )


class PlanStepProposal(BaseModel):
    """LLM-facing step whose arguments survive Gemini function-schema conversion."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    tool: str = Field(min_length=1, max_length=120)
    arguments_json: str = Field(
        default="{}",
        max_length=20_000,
        description="A strict JSON object string containing this tool's arguments; use {} when empty",
    )
    depends_on: list[str] = Field(default_factory=list, max_length=12)
    purpose: str = Field(default="", max_length=300)
    max_retries: int = Field(default=1, ge=0, le=2)
    fallback: PlanFallbackProposal | None = None


class ExecutionPlanProposal(BaseModel):
    """Stable wire schema used only for Gemini structured output."""

    model_config = ConfigDict(extra="ignore")

    intent: Literal["CONVERSATION", "SOURCE_CONTENT", "PERSONAL_CALCULATION", "MIXED"] | None = Field(
        default=None,
        description="CONVERSATION: ordinary dialogue, clarification or general guidance requiring no institutional facts/calculations. SOURCE_CONTENT: ask what stored documents say or request a form/image, including personal applicability of a document. PERSONAL_CALCULATION: calculate or inspect the user's saved academic data. MIXED: both.",
    )
    reply: str = Field(default="", max_length=6000,
        description="Natural reply only for CONVERSATION; no unsupported HNUE rules, source claims or personal calculations.")
    steps: list[PlanStepProposal] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def conversation_or_tools(self):
        if self.intent == "CONVERSATION":
            if self.steps or not self.reply.strip():
                raise ValueError("CONVERSATION cần reply và không có tool steps")
        elif not self.steps:
            raise ValueError("Câu hỏi nghiệp vụ cần ít nhất một tool step")
        return self


def _decode_arguments_json(value: str, *, step_id: str) -> dict[str, Any]:
    stripped = value.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Bước {step_id} có arguments_json không phải JSON object hợp lệ") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Bước {step_id} cần arguments_json là JSON object")
    return parsed


def materialize_execution_plan(value: Any) -> ExecutionPlan:
    """Convert the restricted Gemini wire format into the validated runtime DAG."""
    if isinstance(value, ExecutionPlan):
        return value
    if isinstance(value, dict):
        steps = value.get("steps")
        # Keep compatibility with tests and older providers that already return
        # the runtime structure with a real arguments object.
        if isinstance(steps, list) and any(
            isinstance(step, dict) and "arguments" in step for step in steps
        ):
            return ExecutionPlan.model_validate(value)
    proposal = value if isinstance(value, ExecutionPlanProposal) else ExecutionPlanProposal.model_validate(value)
    steps: list[PlanStep] = []
    for item in proposal.steps:
        fallback = None
        if item.fallback is not None:
            fallback = PlanFallback(
                tool=item.fallback.tool,
                arguments=_decode_arguments_json(
                    item.fallback.arguments_json,
                    step_id=f"{item.id}.fallback",
                ),
                when=item.fallback.when,
            )
        steps.append(PlanStep(
            id=item.id,
            tool=item.tool,
            arguments=_decode_arguments_json(item.arguments_json, step_id=item.id),
            depends_on=item.depends_on,
            purpose=item.purpose,
            max_retries=item.max_retries,
            fallback=fallback,
        ))
    return ExecutionPlan(steps=steps)


class StepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str
    tool: str
    depends_on: list[str] = Field(default_factory=list)
    state: Literal["completed", "blocked"]
    outcome: StepOutcome
    attempts: int = 0
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    trace_call_ids: list[str] = Field(default_factory=list)
    fallback_used: bool = False


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["VERIFIED", "PARTIAL", "FAILED"]
    can_finalize: bool
    usable_steps: list[str] = Field(default_factory=list)
    unusable_steps: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


@dataclass
class ExecutionState:
    plan: ExecutionPlan
    working_memory: dict[str, StepResult]
    rounds: list[list[str]]
    verification: VerificationReport | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "execution_plan": [step.model_dump(mode="json") for step in self.plan.steps],
            "working_memory": {
                step_id: result.model_dump(mode="json")
                for step_id, result in self.working_memory.items()
            },
            "execution_rounds": deepcopy(self.rounds),
            "verification": self.verification.model_dump(mode="json") if self.verification else None,
        }


InvokeTool = Callable[[str, dict[str, Any], str], Awaitable[tuple[dict, dict]]]


def classify_result(result: dict[str, Any], trace: dict[str, Any]) -> StepOutcome:
    """Convert heterogeneous business statuses into four executor outcomes."""
    status = str(result.get("status") or "ERROR").upper()
    error_type = str((trace.get("error") or {}).get("type") or "")
    if status == "INVALID_ARGUMENTS" or error_type in {"ValidationError", "UnsupportedTool"}:
        return "param_error"
    if status == "ERROR":
        return "errored"
    if status == "NEEDS_CONFIRMATION" and result.get("confirmation_token"):
        return "usable"
    data = result.get("data")
    if data is not None and data not in ({}, [], ""):
        return "usable"
    return "empty"


def _resolve_schema(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    reference = schema.get("$ref")
    if not isinstance(reference, str) or not reference.startswith("#/$defs/"):
        return schema
    return root.get("$defs", {}).get(reference.rsplit("/", 1)[-1], schema)


def _coerce_value(value: Any, schema: dict[str, Any], root: dict[str, Any]) -> Any:
    schema = _resolve_schema(schema, root)
    alternatives = schema.get("anyOf") or schema.get("oneOf") or []
    if alternatives:
        candidates = [item for item in alternatives if item.get("type") != "null"]
        for candidate in candidates:
            converted = _coerce_value(value, candidate, root)
            if converted != value or candidate.get("type") == type(value).__name__:
                return converted
        return value

    enum = schema.get("enum")
    if enum and isinstance(value, str):
        match = next((item for item in enum if str(item).casefold() == value.casefold()), None)
        if match is not None:
            value = match

    kind = schema.get("type")
    if kind == "object" and isinstance(value, dict):
        properties = schema.get("properties", {})
        # Unknown arguments are never forwarded to an extra=forbid tool input.
        return {
            key: _coerce_value(item, properties.get(key, {}), root)
            for key, item in value.items()
            if key in properties
        }
    if kind == "array" and isinstance(value, list):
        return [_coerce_value(item, schema.get("items", {}), root) for item in value]
    if kind == "number" and isinstance(value, str):
        try:
            return float(value.strip().replace(",", "."))
        except ValueError:
            return value
    if kind == "integer" and isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return value
    if kind == "boolean" and isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "co", "có"}:
            return True
        if normalized in {"false", "0", "no", "khong", "không"}:
            return False
    return value


def repair_arguments(arguments: dict[str, Any], input_model: type[BaseModel] | None) -> dict[str, Any]:
    """Apply only deterministic schema repairs; never ask the model to execute a tool."""
    if input_model is None:
        return arguments
    schema = input_model.model_json_schema()
    repaired = _coerce_value(deepcopy(arguments), schema, schema)
    return repaired if isinstance(repaired, dict) else arguments


def _lookup_reference(reference: str, memory: dict[str, StepResult]) -> Any:
    parts = reference.split(".")
    if not parts or parts[0] not in memory:
        raise KeyError(f"working_memory không có step {parts[0] if parts else reference}")
    result = memory[parts[0]]
    remaining = parts[1:]
    if remaining and remaining[0] in {"output", "outcome", "arguments", "error", "state"}:
        value: Any = result.model_dump(mode="json")
    else:
        value = result.output
    for part in remaining:
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(f"Không thể resolve $ref {reference} tại {part}")
    return deepcopy(value)


def resolve_references(value: Any, memory: dict[str, StepResult]) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            return _lookup_reference(value["$ref"], memory)
        return {key: resolve_references(item, memory) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_references(item, memory) for item in value]
    return value


class DocumentDependencyBindingError(ValueError):
    """A source reference cannot be inferred from dependency ordering alone."""


def _unique_upstream_source(dependencies: list[str], memory: dict[str, StepResult]) -> list[str]:
    """Read source identities only from allowlisted structured tool outputs.

    Titles, excerpts, navigation/embedded links and provenance strings never
    supply URLs. Several chunks may identify one source; different versions or
    catalog items remain ambiguous even when they share a URL.
    """
    from app.services.knowledge_sources import canonical_source_url

    urls: set[str] = set()
    versions: set[int] = set()
    catalog_items: set[str] = set()
    for dependency in dependencies:
        result = memory[dependency]
        output = result.output or {}
        if result.state != "completed" or result.outcome in {"param_error", "errored"}:
            raise DocumentDependencyBindingError("Bước tìm nguồn chưa có kết quả có thể sử dụng.")
        rows, version_key = [], None
        if result.tool == "list_knowledge_catalog" and output.get("status") == "OK":
            data = output.get("data")
            items = data.get("items") if isinstance(data, dict) else None
            if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
                raise DocumentDependencyBindingError("Danh sách chưa xác định duy nhất một tài liệu để đọc toàn bộ.")
            if not isinstance(items[0].get("item_id"), str) or not items[0]["item_id"]:
                raise DocumentDependencyBindingError("Mục danh sách thiếu định danh nguồn.")
            catalog_items.add(items[0]["item_id"])
            rows = items
        elif result.tool == "search_official_documents":
            if output.get("status") == "NEEDS_REVIEW":
                rows, version_key = output.get("reference_links"), "version_id"
            elif output.get("status") == "OK":
                data = output.get("data")
                report = data.get("citation_report") if isinstance(data, dict) else None
                evidence = data.get("evidence") if isinstance(data, dict) else None
                if (not isinstance(report, dict) or report.get("status") != "VERIFIED"
                        or not isinstance(evidence, list)
                        or any(not isinstance(item, dict) or not isinstance(item.get("citation"), dict)
                               for item in evidence)):
                    raise DocumentDependencyBindingError("Kết quả tìm nguồn thiếu định danh đã kiểm tra.")
                rows, version_key = [item["citation"] for item in evidence], "document_version_id"
        if not isinstance(rows, list) or not rows:
            raise DocumentDependencyBindingError("Chưa có nguồn tài liệu cụ thể cho phần đọc toàn bộ.")
        for row in rows:
            if not isinstance(row, dict):
                raise DocumentDependencyBindingError("Định danh nguồn không hợp lệ.")
            try:
                urls.add(canonical_source_url(row.get("source_url")))
            except (ValueError, TypeError):
                raise DocumentDependencyBindingError("Định danh nguồn không hợp lệ.") from None
            if version_key:
                version = row.get(version_key)
                if type(version) is not int or version <= 0:
                    raise DocumentDependencyBindingError("Nguồn thiếu phiên bản cụ thể.")
                versions.add(version)
    if len(urls) != 1 or len(versions) > 1 or len(catalog_items) > 1:
        raise DocumentDependencyBindingError("Có nhiều nguồn hoặc phiên bản; chưa có lựa chọn duy nhất để đọc toàn bộ.")
    return list(urls)


class PlannerExecutor:
    """Deterministic DAG scheduler around a model-produced plan."""

    def __init__(self, invoke_tool: InvokeTool, definitions: dict[str, Any]):
        self.invoke_tool = invoke_tool
        self.definitions = definitions

    async def run(self, plan: ExecutionPlan) -> ExecutionState:
        memory: dict[str, StepResult] = {}
        rounds: list[list[str]] = []
        self.state = ExecutionState(plan=plan, working_memory=memory, rounds=rounds)
        pending = {step.id: step for step in plan.steps}

        async def run_and_record(step: PlanStep) -> StepResult:
            result = await self._run_step(step, memory)
            # A slow sibling must not hide completed evidence on cancellation.
            memory[result.step_id] = result
            return result

        while pending:
            ready = [
                step for step in plan.steps
                if step.id in pending and all(dependency in memory for dependency in step.depends_on)
            ]
            if not ready:  # Defensive: ExecutionPlan already rejects cycles.
                raise RuntimeError("Không còn step sẵn sàng; execution plan không thể tiến triển")
            rounds.append([step.id for step in ready])
            results = await asyncio.gather(*(run_and_record(step) for step in ready))
            for result in results:
                pending.pop(result.step_id, None)

        return self.state

    async def _run_step(self, step: PlanStep, memory: dict[str, StepResult]) -> StepResult:
        binding = step.document_context.binding if step.document_context else None
        if binding is not None:
            try:
                if binding == "UNRESOLVED":
                    raise DocumentDependencyBindingError(
                        "Kế hoạch chưa chỉ rõ cách dùng kết quả của bước trước; yêu cầu này đang chờ kiểm tra.")
                arguments = deepcopy(step.arguments)
                arguments["source_urls"] = _unique_upstream_source(step.depends_on, memory)
            except DocumentDependencyBindingError as exc:
                return StepResult(step_id=step.id, tool=step.tool, depends_on=step.depends_on,
                    state="blocked", outcome="empty", arguments=deepcopy(step.arguments),
                    output={"status": "NEEDS_INPUT" if binding == "UNIQUE_UPSTREAM_SOURCE" else "NEEDS_REVIEW",
                            "data": None, "missing_data": [str(exc)]},
                    error={"type": "DocumentDependencyBindingError", "message": str(exc)})

        blocked_by = [
            dependency for dependency in step.depends_on
            if memory[dependency].outcome != "usable" and binding != "UNIQUE_UPSTREAM_SOURCE"
        ]
        if blocked_by:
            return StepResult(
                step_id=step.id,
                tool=step.tool,
                depends_on=step.depends_on,
                state="blocked",
                outcome="errored",
                error={
                    "type": "DependencyNotUsable",
                    "message": "Dependency không usable: " + ", ".join(blocked_by),
                },
            )

        try:
            arguments = resolve_references(arguments if binding else step.arguments, memory)
        except (KeyError, TypeError, IndexError) as exc:
            return StepResult(
                step_id=step.id,
                tool=step.tool,
                depends_on=step.depends_on,
                state="completed",
                outcome="param_error",
                arguments=step.arguments,
                error={"type": type(exc).__name__, "message": str(exc)},
            )

        definition = self.definitions.get(step.tool)
        trace_ids: list[str] = []
        result: dict[str, Any] = {"status": "ERROR", "data": None}
        trace: dict[str, Any] = {"error": {"type": "UnsupportedTool", "message": step.tool}}
        outcome: StepOutcome = "param_error"
        attempts = 0

        if definition is not None:
            for attempt in range(step.max_retries + 1):
                attempts += 1
                call_id = step.id if attempt == 0 else f"{step.id}.retry-{attempt}"
                result, trace = await self.invoke_tool(step.tool, arguments, call_id)
                trace_ids.append(trace.get("call_id", call_id))
                outcome = classify_result(result, trace)
                if outcome not in {"param_error", "errored"}:
                    break
                if attempt >= step.max_retries:
                    break
                if outcome == "param_error":
                    repaired = repair_arguments(arguments, getattr(definition, "input_model", None))
                    if repaired == arguments:
                        break
                    arguments = repaired
        else:
            error_result, error_trace = await self.invoke_tool(step.tool, arguments, step.id)
            result, trace = error_result, error_trace
            trace_ids.append(trace.get("call_id", step.id))
            outcome = classify_result(result, trace)
            attempts = 1

        fallback_used = False
        final_tool = step.tool
        if (step.fallback and outcome in step.fallback.when
                and not (outcome == "empty" and result.get("reference_links"))):
            fallback_definition = self.definitions.get(step.fallback.tool)
            if fallback_definition is not None:
                fallback_used = True
                final_tool = step.fallback.tool
                try:
                    arguments = resolve_references(step.fallback.arguments, memory)
                    result, trace = await self.invoke_tool(
                        step.fallback.tool, arguments, f"{step.id}.fallback"
                    )
                    trace_ids.append(trace.get("call_id", f"{step.id}.fallback"))
                    outcome = classify_result(result, trace)
                    attempts += 1
                except (KeyError, TypeError, IndexError) as exc:
                    outcome = "param_error"
                    trace = {"error": {"type": type(exc).__name__, "message": str(exc)}}

        return StepResult(
            step_id=step.id,
            tool=final_tool,
            depends_on=step.depends_on,
            state="completed",
            outcome=outcome,
            attempts=attempts,
            arguments=arguments,
            output=result,
            error=deepcopy(trace.get("error")),
            trace_call_ids=trace_ids,
            fallback_used=fallback_used,
        )


def verify_execution(state: ExecutionState) -> VerificationReport:
    """Verify graph completion and evidence usability before response synthesis."""
    expected = [step.id for step in state.plan.steps]
    issues: list[str] = []
    missing_steps = [step_id for step_id in expected if step_id not in state.working_memory]
    if missing_steps:
        issues.append("Thiếu kết quả cho step: " + ", ".join(missing_steps))

    usable = [
        step_id for step_id in expected
        if step_id in state.working_memory and state.working_memory[step_id].outcome == "usable"
    ]
    unusable = [step_id for step_id in expected if step_id not in usable]
    missing_data: list[str] = []
    for step_id in expected:
        item = state.working_memory.get(step_id)
        if item is None:
            continue
        output = item.output or {}
        missing_data.extend(str(value) for value in output.get("missing_data") or [])
        if item.state == "blocked":
            issues.append(f"{step_id} bị chặn bởi dependency")
        elif item.outcome in {"param_error", "errored"}:
            issues.append(f"{step_id} kết thúc với {item.outcome}")

    if not issues and not unusable:
        status = "VERIFIED"
    elif usable or any(
        (state.working_memory.get(step_id) and state.working_memory[step_id].outcome == "empty")
        for step_id in expected
    ):
        status = "PARTIAL"
    else:
        status = "FAILED"

    report = VerificationReport(
        status=status,
        # An all-empty run is still useful to the deterministic renderer, but
        # gives a generative finalizer no positive evidence to summarize.
        can_finalize=not missing_steps and status != "FAILED" and bool(usable),
        usable_steps=usable,
        unusable_steps=unusable,
        missing_data=list(dict.fromkeys(missing_data)),
        issues=issues,
    )
    state.verification = report
    return report
