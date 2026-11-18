"""Router plan v3: the exact prompt, input format and history selection the Qwen3-8B v3 router was trained on.

Source of truth: outputs/router-v3-data-20261107 (plan_v3.py, history_select.py, system_prompt_v3.md). Do not reword the
prompt, capability texts or the assistant-turn view without retraining; tests pin their hashes. The v3 plan is converted
to the v2 plan so validation, Python dispatch, DialogueRoute mapping and the Gemini fallback stay unchanged.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SYSTEM_PROMPT = (Path(__file__).with_name("router_v3_system_prompt.txt")).read_text(encoding="utf-8")
SYSTEM_PROMPT_SHA256 = "78ea26df763035c313d7754abc910f624864ea6c267a043e57ddd43672aacd09"
if hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() != SYSTEM_PROMPT_SHA256:  # pragma: no cover - packaging guard
    raise RuntimeError("router v3 system prompt differs from the trained prompt")

HISTORY_BUDGET = 4500   # Qwen3 tokens for the history only (user 08/11/2026); whole pairs, never over
TAU = 0.005             # reranker threshold chosen by the training-data tau experiment (long_history_v2.py)
KEEP_RECENT = 3
SHORT_WORDS = 6
ANCHOR_KINDS = ("CATALOG", "TUITION", "SCHEDULE")

CAPABILITIES = [
    {"id": "SEARCH_DOCS", "text": "Tra cứu quy chế, quy định, thông báo, thủ tục trong kho tài liệu của trường, có dẫn nguồn"},
    {"id": "FIND_FORM", "text": "Tìm mẫu đơn/biểu mẫu trống, xem ảnh trang tài liệu, mở file gốc"},
    {"id": "CATALOG", "text": "Liệt kê, đếm, lọc, phân trang tên tài liệu theo nhóm trong kho"},
    {"id": "TUITION", "text": "Ước tính học phí theo khóa, ngành và số tín chỉ"},
    {"id": "SCHEDULE", "text": "Xem lịch học cá nhân đã lưu theo ngày/tuần"},
    {"id": "EXPORT_ICS", "text": "Xuất lịch học đã lưu ra tệp .ics"},
    {"id": "NOTIFICATIONS", "text": "Trang Thông báo trong app: người dùng tự mở để xem thông báo trường gửi; chat không đọc trang này, chỉ tra kho tài liệu"},
    {"id": "CHAT_MANAGE", "text": "Tạo chat mới, mở lại, xóa cuộc trò chuyện"},
    {"id": "RENAME_CHAT", "text": "Đổi tên cuộc trò chuyện"},
    {"id": "FILL_FORM", "text": "Điền sẵn thông tin vào mẫu đơn, xuất hoặc nộp đơn"},
    {"id": "TRANSCRIPT", "text": "Đọc, lưu, sửa bảng điểm cá nhân, tính GPA"},
    {"id": "REGISTER_COURSES", "text": "Đăng ký hoặc hủy học phần thay sinh viên"},
]
SUPPORTED = {"SEARCH_DOCS", "FIND_FORM", "CATALOG", "TUITION", "SCHEDULE", "EXPORT_ICS", "NOTIFICATIONS", "CHAT_MANAGE", "RENAME_CHAT"}
EMPTY_PROFILE = {"cohort": None, "program": None, "study_mode": None, "year": None}


def app_capabilities() -> list[dict]:
    return [{"id": c["id"], "supported": c["id"] in SUPPORTED, "text": c["text"]} for c in CAPABILITIES]


# ---- plan v3 (copied from plan_v3.py, the training contract) ----
class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Filters(_S):
    cohort: str | None
    program: str | None
    time_ref: str | None


class Catalog(_S):
    group: Literal["ALL", "FORMS", "DOCUMENTS", "FINANCE", "REGULATIONS", "OTHER"] | None
    query: str = Field(max_length=160)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=20)


class Tuition(_S):
    credits: float | None
    add_credits: float | None


class Schedule(_S):
    scope: Literal["TODAY", "TOMORROW", "THIS_WEEK", "NEXT_WEEK", "NEXT_CLASS", "DATE", "ALL"]
    date_ref: str | None


class Task(_S):
    id: str = Field(pattern=r"^t\d+$")
    kind: Literal["CONTENT", "FORM", "LINK", "PREVIEW", "CATALOG", "TUITION", "SCHEDULE"]
    request: str = Field(min_length=2, max_length=600)
    selected_source_indexes: list[int]
    scope: Literal["SPECIFIC_QUESTION", "WHOLE_DOCUMENT"]
    depends_on_task_ids: list[str]
    filters: Filters
    catalog_request: Catalog | None
    tuition: Tuition | None
    schedule: Schedule | None

    @model_validator(mode="after")
    def per_kind(self):
        if (self.kind == "CATALOG") != (self.catalog_request is not None):
            raise ValueError("catalog_request only and always for CATALOG")
        if (self.kind == "TUITION") != (self.tuition is not None):
            raise ValueError("tuition only and always for TUITION")
        if (self.kind == "SCHEDULE") != (self.schedule is not None):
            raise ValueError("schedule only and always for SCHEDULE")
        if self.kind in {"CATALOG", "TUITION", "SCHEDULE"} and (self.selected_source_indexes or self.scope != "SPECIFIC_QUESTION"):
            raise ValueError("non-document task cannot select sources")
        return self


class Clar(_S):
    question: str = Field(min_length=2, max_length=300)
    blocked_task_ids: list[str]


class Reply(_S):
    kind: Literal["NONE", "GREETING", "THANKS", "CAPABILITY", "UNSUPPORTED", "GENERAL"]
    capability_ids: list[str]
    text: str = Field(max_length=400)

    @model_validator(mode="after")
    def text_only_general(self):
        if bool(self.text) != (self.kind == "GENERAL"):
            raise ValueError("reply.text only (and required) for GENERAL")
        if bool(self.capability_ids) != (self.kind in {"CAPABILITY", "UNSUPPORTED"}):
            raise ValueError("capability_ids only for CAPABILITY/UNSUPPORTED")
        return self


class Profile(_S):
    cohort: str | None
    program: str | None
    study_mode: str | None
    year: str | None


class PlanV3(_S):
    version: Literal[3]
    tasks: list[Task] = Field(max_length=6)
    clarifications: list[Clar]
    reply: Reply
    profile_updates: Profile

    @model_validator(mode="after")
    def links(self):
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate task id")
        if not (self.tasks or self.clarifications or self.reply.kind != "NONE"):
            raise ValueError("empty plan")
        by = {t.id: t for t in self.tasks}
        for c in self.clarifications:
            if not all(b in by for b in c.blocked_task_ids):
                raise ValueError("clarification blocks unknown task")
        for t in self.tasks:
            for d in t.depends_on_task_ids:
                if d not in by or d == t.id:
                    raise ValueError("unknown dependency")
                if not (t.scope == "WHOLE_DOCUMENT" and by[d].kind in {"CONTENT", "FORM", "LINK", "PREVIEW"}
                        and not t.selected_source_indexes):
                    raise ValueError("only discovery -> whole-document dependency allowed")
        return self


# ---- replies the app shows for non-task reply kinds (the router never writes institutional text) ----
_CAP_TEXT = {c["id"]: c["text"] for c in CAPABILITIES}


def reply_text(reply: Reply) -> str:
    if reply.kind == "GENERAL":
        return reply.text
    if reply.kind == "GREETING":
        return "Chào bạn! Mình có thể tra cứu quy chế, thủ tục, biểu mẫu, ước tính học phí và xem lịch học đã lưu."
    if reply.kind == "THANKS":
        return "Không có gì, bạn cần gì cứ hỏi tiếp nhé."
    names = [_CAP_TEXT[i] for i in reply.capability_ids if i in _CAP_TEXT]
    if reply.kind == "CAPABILITY":
        return "App hỗ trợ: " + "; ".join(names) + "." if names else ""
    if reply.kind == "UNSUPPORTED":
        return "App hiện chưa hỗ trợ: " + "; ".join(names) + "." if names else "App hiện chưa hỗ trợ việc này."
    return ""


def _with_filters(task: Task) -> str:
    """v2 has no filters field; keep each stated filter in the standalone request unless already there."""
    request = task.request
    low = request.casefold()
    extra = [f"{label} {value}" for label, value in (("khóa", task.filters.cohort), ("ngành", task.filters.program),
                                                     ("thời gian", task.filters.time_ref))
             if value and value.casefold() not in low]
    return request + (" (" + "; ".join(extra) + ")" if extra else "")


def to_v2(plan: PlanV3) -> dict:
    """v3 plan -> v2 wire dict. TUITION/SCHEDULE become RECORDS (planner + tuition/schedule tools, as v2 did)."""
    tasks = []
    for t in plan.tasks:
        kind = "RECORDS" if t.kind in {"TUITION", "SCHEDULE"} else t.kind
        request = _with_filters(t)
        if t.kind == "TUITION" and t.tuition is not None:
            bits = [f"{t.tuition.credits:g} tín chỉ" if t.tuition.credits is not None else "",
                    f"thêm {t.tuition.add_credits:g} tín chỉ so với lần tính trước" if t.tuition.add_credits is not None else ""]
            bits = [b for b in bits if b and b.split()[0] not in request]
            request += (" (" + "; ".join(bits) + ")") if bits else ""
        if t.kind == "SCHEDULE" and t.schedule is not None and t.schedule.date_ref and t.schedule.date_ref.casefold() not in request.casefold():
            request += f" ({t.schedule.date_ref})"
        tasks.append({"id": t.id, "kind": kind, "request": request[:2000],
                      "selected_source_indexes": list(t.selected_source_indexes), "scope": t.scope,
                      "catalog_request": t.catalog_request.model_dump() if t.catalog_request else None,
                      "depends_on_task_ids": list(t.depends_on_task_ids)})
    return {"version": 2, "tasks": tasks,
            "clarifications": [{"question": c.question, "blocked_task_ids": list(c.blocked_task_ids)} for c in plan.clarifications],
            "conversation_reply": reply_text(plan.reply)}


def turn_view(plan: PlanV3) -> dict:
    """What the next turns' history shows for this turn (stored on the route trace)."""
    view = {"tasks": [{"kind": t.kind, "request": t.request} for t in plan.tasks]}
    if plan.reply.kind != "NONE":
        view["reply_kind"] = plan.reply.kind
    if plan.clarifications:
        view["clarifications"] = [c.question for c in plan.clarifications]
    updates = {k: v for k, v in plan.profile_updates.model_dump().items() if v}
    if updates:
        # Kept on the trace only, never shown in the history view (the trained view has no profile key);
        # chat_profile() folds these into the next turns' `profile`, as the training dialogues did.
        view["profile_updates"] = updates
    return view


def chat_profile(messages: list[dict], base: dict | None = None) -> dict:
    """Profile the student stated earlier in THIS chat (user 11/11: not saved to the account, not shared across chats).
    Built like the training data: start empty, apply each earlier turn's profile_updates in order (later wins)."""
    profile = dict(EMPTY_PROFILE)
    if base:
        # Account profile the person agreed to use in this chat; what they said later in the chat still wins.
        profile.update({k: str(v) for k, v in base.items() if k in profile and v})
    for m in messages:
        content = m.get("content")
        if m.get("role") != "assistant" or not isinstance(content, dict):
            continue
        for call in content.get("tool_calls") or []:
            view = (call.get("output") or {}).get("router_v3_view") if isinstance(call, dict) and isinstance(call.get("output"), dict) else None
            if isinstance(view, dict) and isinstance(view.get("profile_updates"), dict):
                profile.update({k: str(v) for k, v in view["profile_updates"].items() if k in profile and v})
    return profile


# ---- assistant-turn view of a stored AdvisorResponse (only what Python produced; no Gemini summary) ----
_STATUS = {"OK": ("OK", "COMPLETED"), "UNKNOWN": ("UNKNOWN", "NOT_FOUND"), "NEEDS_INPUT": ("NEEDS_INPUT", "ASKED_USER"),
           "NEEDS_CONFIRMATION": ("NEEDS_INPUT", "ASKED_USER"), "ERROR": ("UNKNOWN", "NOT_FOUND"),
           "AI_UNAVAILABLE": ("UNKNOWN", "NOT_FOUND"), "CANCELLED": ("UNKNOWN", "NOT_FOUND")}
_TOOL_KIND = {"search_official_documents": None, "list_knowledge_catalog": "CATALOG",
              "calculate_tuition": "TUITION", "get_class_schedule": "SCHEDULE"}


def _dedup(items):
    return list(dict.fromkeys(i for i in items if i))


def assistant_view(content) -> dict:
    if not isinstance(content, dict):
        return {"tasks": [], "turn_state": {"response_status": "OK", "task_fulfilment": "COMPLETED"}}
    calls = [c for c in content.get("tool_calls") or [] if isinstance(c, dict)]
    stored = next((c.get("output", {}).get("router_v3_view") for c in calls
                   if c.get("name") in {"__dialogue__", "__intent_route__"} and isinstance(c.get("output"), dict)
                   and isinstance(c["output"].get("router_v3_view"), dict)), None)
    if stored is not None:
        view = {"tasks": [{"kind": t["kind"], "request": t["request"]} for t in stored.get("tasks", [])]}
        for key in ("reply_kind", "clarifications"):
            if stored.get(key):
                view[key] = stored[key]
    else:  # turns answered before v3 (or by the Gemini fallback): rebuild tasks from the tools that ran
        tasks = []
        for c in calls:
            name, args = c.get("name"), c.get("arguments") or {}
            if name not in _TOOL_KIND:
                continue
            kind = _TOOL_KIND[name] or str(args.get("search_intent") or "CONTENT")
            request = str(args.get("query") or "").strip() or {"CATALOG": "danh mục tài liệu", "TUITION": "ước tính học phí",
                                                              "SCHEDULE": "lịch học"}.get(kind, "")
            if request and {"kind": kind, "request": request} not in tasks:
                tasks.append({"kind": kind, "request": request})
        view = {"tasks": tasks}
    citations = [c for c in content.get("citations") or [] if isinstance(c, dict)]
    blocks = [b for b in content.get("presentation_blocks") or [] if isinstance(b, dict)]
    urls, titles = [], []
    for c in citations:
        url = c.get("source_url")
        if isinstance(url, str) and url not in urls:
            urls.append(url)
            titles.append(str(c.get("document_title") or "")[:200])
    previews = _dedup(str(b.get("title") or "")[:200] for b in blocks if b.get("type") == "source_table")
    for b in blocks:
        if b.get("type") == "source_table" and isinstance(b.get("source_url"), str) and b["source_url"] not in urls:
            urls.append(b["source_url"])
    titles = _dedup(titles)
    if titles:
        view["section_titles"] = titles
    if previews:
        view["form_previews"] = previews
    if urls:
        view["source_urls"] = urls
    catalogs = [b.get("catalog") for b in blocks if b.get("type") == "catalog" and isinstance(b.get("catalog"), dict)]
    if catalogs:
        cat = catalogs[-1]
        view["catalog"] = {"items": [str(i.get("title") or "") for i in (cat.get("items") or []) if isinstance(i, dict)][:20],
                           "total": cat.get("total", 0)}
    status, fulfil = _STATUS.get(str(content.get("status")), ("OK", "COMPLETED"))
    view["turn_state"] = {"response_status": status, "task_fulfilment": fulfil}
    return view


def full_history(messages: list[dict]) -> list[dict]:
    """Stored chat messages -> training-format pairs (user text verbatim, assistant view). Unpaired rows are dropped."""
    pairs, pending = [], None
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role == "user" and isinstance(content, str):
            pending = content
        elif role == "assistant" and pending is not None:
            if isinstance(content, dict) and content.get("memory_kind"):
                continue  # model summaries/recall notes are not part of the trained history
            pairs.append([{"role": "user", "content": pending}, {"role": "assistant", "content": assistant_view(content)}])
            pending = None
    return renumber(pairs)


# ---- history selection (copied from history_select.py, approved 08/11/2026) ----
def pairs_of(history):
    return [history[i:i + 2] for i in range(0, len(history) - 1, 2)
            if history[i]["role"] == "user" and history[i + 1]["role"] == "assistant"]


def renumber(pairs):
    out = []
    for n, (u, a) in enumerate(pairs):
        out += [{"sequence": 2 * n + 1, "role": u["role"], "content": u["content"]},
                {"sequence": 2 * n + 2, "role": a["role"], "content": a["content"]}]
    return out


def pair_text(pair):
    a = pair[1]["content"] if isinstance(pair[1]["content"], dict) else {}
    bits = [pair[0]["content"], " | ".join(t["request"] for t in a.get("tasks", []))]
    bits += a.get("section_titles", []) or []
    bits += [p.get("title", "") if isinstance(p, dict) else str(p) for p in a.get("form_previews", []) or []]
    cat = a.get("catalog") or {}
    bits += [it.get("title", "") if isinstance(it, dict) else str(it) for it in (cat.get("items") or [])[:10]]
    return "\n".join(b for b in bits if b)


def anchors(pairs):
    idx = set()
    for i in range(len(pairs) - 1, -1, -1):
        if (pairs[i][1]["content"] or {}).get("clarifications"):
            idx.add(i)
            break
    for kind in ANCHOR_KINDS:
        for i in range(len(pairs) - 1, -1, -1):
            if any(t.get("kind") == kind for t in (pairs[i][1]["content"] or {}).get("tasks", [])):
                idx.add(i)
                break
    return idx


def select(message, history, *, budget, tau, count_tokens, score=None):
    """Return (kept_history, info). count_tokens(list_of_messages) -> int. score(query, texts) -> list[float]."""
    pairs = pairs_of(history)
    total = count_tokens(renumber(pairs))
    if total <= budget:
        return renumber(pairs), {"mode": "ALL", "omitted_turns": 0, "tokens": total, "selector": "all"}
    n = len(pairs)
    recent = list(range(max(0, n - KEEP_RECENT), n))
    while len(recent) > 1 and count_tokens(renumber([pairs[i] for i in recent])) > budget:
        recent = recent[1:]
    chosen = set(recent)
    for i in sorted(anchors(pairs), reverse=True):
        if i not in chosen and count_tokens(renumber([pairs[j] for j in sorted(chosen | {i})])) <= budget:
            chosen.add(i)
    rest = [i for i in range(n) if i not in chosen]
    selector, scores = "reranker", {}
    query = message
    if len(message.split()) < SHORT_WORDS:
        prev_users = [p[0]["content"] for p in pairs]
        if prev_users:
            query = prev_users[-1] + "\n" + message
    order = []
    if rest and score is not None:
        try:
            vals = score(query, [pair_text(pairs[i]) for i in rest])
            scores = dict(zip(rest, vals))
            order = [i for i in sorted(rest, key=lambda i: -scores[i]) if scores[i] >= tau]
        except Exception:
            selector = "recency_fallback"
            order = sorted(rest, reverse=True)
    elif rest:
        selector = "recency_fallback"
        order = sorted(rest, reverse=True)
    for i in order:
        if count_tokens(renumber([pairs[j] for j in sorted(chosen | {i})])) <= budget:
            chosen.add(i)
    kept = [pairs[j] for j in sorted(chosen)]
    hist = renumber(kept)
    return hist, {"mode": "RERANKED", "omitted_turns": n - len(kept), "tokens": count_tokens(hist), "selector": selector}


def history_json(history) -> str:
    """The serialization the training budget counted (compact JSON)."""
    return json.dumps(history, ensure_ascii=False, separators=(",", ":"))


URL_RE = re.compile(r'https?://[^\s"\'<>)]+')  # build_check.py, the newest v3 data convention (user 11/11)


def sources(message: str, history: list[dict]) -> list[dict]:
    """Training order (build_check.py): current-message URLs, assistant source_urls, then earlier user URLs.
    URLs are kept as typed (all new v3 rows); only rows converted from the old v2 set stripped trailing punctuation."""
    urls = URL_RE.findall(message)
    urls += [u for h in history if h["role"] == "assistant" and isinstance(h["content"], dict)
             for u in h["content"].get("source_urls", [])]
    urls += [u for h in history if h["role"] == "user" and isinstance(h["content"], str) for u in URL_RE.findall(h["content"])]
    return [{"index": k, "url": u} for k, u in enumerate(dict.fromkeys(urls), 1)]


def payload(message: str, history: list[dict], info: dict, sources: list[dict], profile: dict | None = None) -> dict:
    """Key order as in the training rows."""
    return {"message": message, "history": history,
            "history_selection": {"mode": info["mode"], "omitted_turns": info["omitted_turns"]},
            "available_sources": sources, "profile": dict(profile or EMPTY_PROFILE), "app_capabilities": app_capabilities()}
