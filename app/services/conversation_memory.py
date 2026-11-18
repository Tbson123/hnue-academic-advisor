"""Bounded, per-conversation memory; summaries are context, never evidence.

This module does not invoke a model. References and URLs are checked against original
stored messages, and callers persist drafts through ConversationRepository's CAS.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


SUMMARY_MAX_BYTES = 8192
_URL = re.compile(r"(?:\b[a-z][a-z0-9+.-]*://|www\.)", re.IGNORECASE)


class MemoryModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class MessageReference(MemoryModel):
    sequence: int = Field(ge=1)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class SummaryItem(MemoryModel):
    text: str = Field(min_length=1, max_length=400)
    references: list[MessageReference] = Field(min_length=1, max_length=4)


class SelectedSource(MemoryModel):
    reference: MessageReference
    source_index: int = Field(ge=1)


class ConversationSummaryDraft(MemoryModel):
    version: Literal[1]
    goals: list[SummaryItem] = Field(max_length=8)
    constraints: list[SummaryItem] = Field(max_length=8)
    open_questions: list[SummaryItem] = Field(max_length=8)
    selected_sources: list[SelectedSource] = Field(max_length=8)


# Compatibility name for code that treats the model as a validated payload.
SummaryPayload = ConversationSummaryDraft


def summary_wire_schema() -> dict:
    """Simple provider schema; Python retains all semantic/provenance constraints.

    Bounded nested arrays/references can exceed Vertex's schema decoder limits.
    Inline references and keep only shape/type/required/enum at the provider.
    """
    schema = ConversationSummaryDraft.model_json_schema()
    definitions = schema.get("$defs", {})
    allowed = {"type", "properties", "items", "required", "enum", "title", "description"}

    def shape(node):
        if "$ref" in node:
            return shape(definitions[node["$ref"].rsplit("/", 1)[1]])
        result = {key: value for key, value in node.items() if key in allowed}
        if "const" in node:
            result["enum"] = [node["const"]]
        if "properties" in result:
            result["properties"] = {key: shape(value) for key, value in result["properties"].items()
                                    if key != "content_hash"}
        if "required" in result:
            result["required"] = [key for key in result["required"] if key != "content_hash"]
        if "items" in result:
            result["items"] = shape(result["items"])
        return result

    return shape(schema)


def summary_model_input(request: dict) -> dict:
    """Do not ask a language model to reproduce opaque content hashes."""
    def without_hash(value):
        if isinstance(value, dict):
            return {key: without_hash(item) for key, item in value.items() if key != "content_hash"}
        if isinstance(value, list):
            return [without_hash(item) for item in value]
        return value
    return without_hash(request)


def bind_summary_references(result: Any, request: dict) -> dict:
    """Attach hashes from the immutable snapshot; never accept model-supplied hashes.

    References in a previous summary were already validated by the repository.
    Persistence validates this enriched draft against original stored messages again.
    """
    hashes = {message["sequence"]: message["content_hash"] for message in request["messages"]}
    previous = request.get("previous_summary") or {}
    for field in ("goals", "constraints", "open_questions"):
        for item in previous.get(field, []):
            hashes.update((ref["sequence"], ref["content_hash"]) for ref in item["references"])
    for source in previous.get("selected_sources", []):
        ref = source["reference"]
        hashes[ref["sequence"]] = ref["content_hash"]

    def bind(ref):
        if (not isinstance(ref, dict) or set(ref) != {"sequence"}
                or type(ref["sequence"]) is not int or ref["sequence"] not in hashes):
            raise ValueError("Unknown summary message reference")
        return {"sequence": ref["sequence"], "content_hash": hashes[ref["sequence"]]}

    if not isinstance(result, dict):
        raise ValueError("Missing summary object")
    draft = deepcopy(result)
    for field in ("goals", "constraints", "open_questions"):
        for item in draft.get(field, []):
            item["references"] = [bind(ref) for ref in item.get("references", [])]
    for source in draft.get("selected_sources", []):
        source["reference"] = bind(source.get("reference"))
    return draft


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def estimate_token_upper_bound(value: Any) -> int:
    """Conservative UTF-8 byte estimate, NOT an exact tokenizer measurement.

    Byte-level model tokens normally cannot outnumber input bytes. Chat template,
    schema and special-token overhead must be reserved separately by the caller.
    No model/tokenizer is downloaded or loaded here.
    """
    return len((value if isinstance(value, str) else _json(value)).encode("utf-8"))


def message_content_hash(role: str, content: Any) -> str:
    return hashlib.sha256(_json({"role": role, "content": content}).encode("utf-8")).hexdigest()


def _source_urls(role: str, content: Any) -> list[str]:
    # Reuse the exact URL normalization used by the router; never scan tool traces.
    from app.services.conversation_routing import _text_urls

    if isinstance(content, str):
        return list(dict.fromkeys(_text_urls(content)))
    if role != "assistant" or not isinstance(content, dict):
        return []
    values = [str(content.get("summary") or "")]
    for section in content.get("sections", []):
        if isinstance(section, dict):
            values.extend([str(section.get("content") or ""),
                           *(str(item) for item in section.get("items", []))])
    for block in [*content.get("citations", []), *content.get("presentation_blocks", [])]:
        if not isinstance(block, dict):
            continue
        if isinstance(block.get("source_url"), str):
            values.append(block["source_url"])
        if block.get("type") == "catalog":
            values.extend(str(item.get("source_url") or "")
                          for item in (block.get("catalog") or {}).get("items", [])
                          if isinstance(item, dict))
    return list(dict.fromkeys(url for value in values for url in _text_urls(value)))


def message_record(sequence: int, role: str, content: Any) -> dict:
    """Hash the original content, exposing only visible assistant prose to a model."""
    if role == "assistant" and isinstance(content, dict):
        projected = {key: deepcopy(content[key]) for key in ("summary", "missing_inputs") if key in content}
        from app.services.qwen_context import prior_queries, visible_source_titles
        queries, titles = prior_queries(content), visible_source_titles(content)
        if queries:
            projected['routing_queries'] = queries
        if titles:
            projected['source_titles'] = titles
        if content.get('feedback') in {'like', 'dislike'}:
            projected['feedback'] = content['feedback']
        for trace in reversed(content.get('tool_calls') or []):
            if (isinstance(trace, dict) and trace.get('name') in {'__dialogue__', '__intent_route__'}
                    and (trace.get('arguments') or {}).get('provider') == 'local'
                    and not trace.get('error')):
                questions = (trace.get('output') or {}).get('context_clarifications')
                if isinstance(questions, list) and all(isinstance(q, str) for q in questions):
                    projected['router_clarifications'] = [q[:500] for q in questions[:8]]
                break
        from app.services.context_harness import visible_turn_state
        turn_state = visible_turn_state(content)
        if turn_state is not None:
            projected["turn_state"] = turn_state
        projected["sections"] = [
            {key: deepcopy(section[key]) for key in ("title", "content", "items") if key in section}
            for section in content.get("sections", []) if isinstance(section, dict)
        ]
        projected["form_previews"] = [
            {"title": str(block.get("title") or "")[:200]}
            for block in content.get("presentation_blocks", [])
            if isinstance(block, dict) and block.get("type") == "source_table"][:8]
        if content.get("form_previews"):
            projected["form_previews"] = [{"title": str(block.get("title") or "")[:200]}
                for block in content["form_previews"] if isinstance(block, dict)][:8]
        projected["presentation_blocks"] = [{"type": "catalog", "catalog": {
            **{key: (block.get("catalog") or {}).get(key) for key in ("group", "query", "page", "pages")},
            "items": [{"title": str(item.get("title") or "")[:240], "source_url": item.get("source_url")}
                      for item in (block.get("catalog") or {}).get("items", [])[:10] if isinstance(item, dict)]}}
            for block in content.get("presentation_blocks", [])
            if isinstance(block, dict) and block.get("type") == "catalog"][-1:]
    else:
        projected = deepcopy(content)
    return {"sequence": sequence, "role": role, "content": projected,
            "content_hash": message_content_hash(role, content),
            "source_urls": _source_urls(role, content)}


def validate_summary(payload: Any, messages: list[dict], covered_sequence: int) -> dict:
    if isinstance(payload, ConversationSummaryDraft):
        payload = payload.model_dump(mode="json")
    draft = ConversationSummaryDraft.model_validate(payload)
    normalized = draft.model_dump(mode="json")
    if estimate_token_upper_bound(normalized) > SUMMARY_MAX_BYTES:
        raise ValueError("Summary exceeds the memory byte budget")
    by_sequence = {message["sequence"]: message for message in messages}

    def original(reference: MessageReference) -> dict:
        message = by_sequence.get(reference.sequence)
        if (reference.sequence > covered_sequence or message is None
                or message.get("content_hash") != reference.content_hash):
            raise ValueError("Summary reference is absent or stale")
        return message

    for item in [*draft.goals, *draft.constraints, *draft.open_questions]:
        if _URL.search(item.text):
            raise ValueError("Summary text cannot supply URLs")
        for reference in item.references:
            original(reference)
    for source in draft.selected_sources:
        message = original(source.reference)
        if source.source_index > len(message.get("source_urls", [])):
            raise ValueError("Summary source index is absent from the original message")
    return normalized


def summary_source_urls(summary: Any, messages: list[dict], covered_sequence: int | None = None) -> list[str]:
    covered = covered_sequence if covered_sequence is not None else max(
        (message["sequence"] for message in messages), default=0)
    normalized = validate_summary(summary, messages, covered)
    by_sequence = {message["sequence"]: message for message in messages}
    return list(dict.fromkeys(by_sequence[source["reference"]["sequence"]]["source_urls"][source["source_index"] - 1]
                             for source in normalized["selected_sources"]))


def prepare_incremental_summary(snapshot: dict, *, recent_messages: int = 6,
                                max_input_tokens: int = 6000, max_output_tokens: int = 1000) -> dict | None:
    """Select a contiguous older prefix, in complete pairs, within a byte estimate.

    The two budgets include output reservation but exclude the caller's instruction
    and schema overhead. A message is never silently truncated or skipped.
    """
    if recent_messages < 0 or max_input_tokens <= max_output_tokens:
        raise ValueError("Invalid summary budget")
    messages = sorted(snapshot["messages"], key=lambda item: item["sequence"])
    covered = snapshot.get("covered_sequence", 0)
    previous = snapshot.get("summary")
    if previous is not None:
        previous = validate_summary(previous, messages, covered)
    upper = max(0, snapshot["message_count"] - recent_messages)
    upper -= upper % 2
    pending = [message for message in messages if covered < message["sequence"] <= upper]
    request = {"previous_summary": previous, "messages": [], "covered_sequence": covered}
    for offset in range(0, len(pending) - 1, 2):
        pair = pending[offset:offset + 2]
        if [item["sequence"] for item in pair] != [request["covered_sequence"] + 1, request["covered_sequence"] + 2]:
            raise ValueError("Summary input is not a contiguous message prefix")
        candidate = {**request, "messages": [*request["messages"], *pair], "covered_sequence": pair[-1]["sequence"]}
        if estimate_token_upper_bound(candidate) + max_output_tokens > max_input_tokens:
            break
        request = candidate
    return request if request["messages"] else None


def summary_context(snapshot: dict) -> dict | None:
    """Return tagged context with URLs resolved only from selected original indexes."""
    if snapshot.get("summary") is None:
        return None
    summary = validate_summary(snapshot["summary"], snapshot["messages"], snapshot["covered_sequence"])
    lines = ["BỘ NHỚ HỘI THOẠI ĐÃ TÓM TẮT (chỉ giúp hiểu ngữ cảnh, không phải bằng chứng):"]
    for field, label in (("goals", "Mục tiêu"), ("constraints", "Ràng buộc"), ("open_questions", "Chưa rõ")):
        lines.extend(f"{label}: {item['text']}" for item in summary[field])
    return {"role": "assistant", "content": {"memory_kind": "conversation_summary",
            "summary": "\n".join(lines),
            "source_urls": summary_source_urls(summary, snapshot["messages"], snapshot["covered_sequence"])},
            "memory_revision": snapshot["history_revision"], "covered_sequence": snapshot["covered_sequence"]}
