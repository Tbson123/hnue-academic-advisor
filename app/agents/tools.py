"""Read-only tool registry and validated dispatch for the advisor."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable
from uuid import uuid4

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.agents.session_store import session_store
from app.agents.academic_tools import build_definitions


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[["ToolContext", BaseModel], dict]
    mutating: bool = False
    output_model: type[BaseModel] | None = None

    def catalog(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_model.model_json_schema(),
            "output_schema": self.output_model.model_json_schema() if self.output_model else None,
            "mutating": self.mutating,
        }


@dataclass
class ToolContext:
    session_id: str
    db: Session
    document_retry: bool = False



def missing(*items: str, status: str = "NEEDS_INPUT") -> dict:
    return {"status": status, "data": None, "warnings": [], "missing_data": list(items), "assumptions": [], "provenance": []}


TOOLS = build_definitions(ToolDefinition)
TOOL_MAP = {tool.name: tool for tool in TOOLS}


def catalog() -> list[dict]:
    return [tool.catalog() for tool in TOOLS]


def execute_tool(*, name: str, arguments: dict, session_id: str, db: Session, request_id: str,
                 confirmed: bool = False, call_id: str | None = None,
                 llm_only: bool = False, document_retry: bool = False) -> tuple[dict, dict]:
    call_id = call_id or f"call_{uuid4().hex[:12]}"
    definition = TOOL_MAP.get(name)
    started = time.perf_counter()
    trace = {"request_id": request_id, "call_id": call_id, "name": name, "description": definition.description if definition else None,
        "input_schema": definition.input_model.model_json_schema() if definition else None,
        "output_schema": definition.output_model.model_json_schema() if definition and definition.output_model else None,
        "arguments": arguments, "output": None, "error": None, "duration_ms": 0}
    if document_retry:
        trace["retrieval_strategy"] = "SPARSE_RERANK"
    try:
        if definition is None or (document_retry and name != "search_official_documents"):
            result = missing(f"Tool không được phép trong catalog LLM: {name}", status="UNSUPPORTED")
            trace["error"] = {"type": "UnsupportedTool", "message": result["missing_data"][0]}
        else:
            parsed = definition.input_model.model_validate(arguments)
            result = definition.handler(ToolContext(session_id, db, document_retry=document_retry), parsed)
            if definition.output_model:
                result = definition.output_model.model_validate(result).model_dump(mode="json")
        trace["output"] = result
    except ValidationError as exc:
        result = missing(*[f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()], status="INVALID_ARGUMENTS")
        trace["error"] = {"type": "ValidationError", "message": str(exc)}
        trace["output"] = result
    except Exception as exc:
        db.rollback()
        result = missing(str(exc), status="ERROR")
        trace["error"] = {"type": type(exc).__name__, "message": str(exc)}
        trace["output"] = result
    trace["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
    session_store.add_trace(session_id, trace)
    return result, trace
