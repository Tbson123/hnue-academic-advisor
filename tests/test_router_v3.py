"""Router v3 contract: prompt/wire identical to training, history view/selection, v3 -> v2 conversion, local call."""
import hashlib
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from app.services import local_router, router_v3
from app.services.router_plan import validate_plan

PACKAGE = Path("/data/outputs/router-v3-data-20261107/colab-router-v3-20261109")
needs_package = pytest.mark.skipif(not (PACKAGE / "data" / "val.jsonl").exists(), reason="training package not on this machine")


def val_rows():
    return [json.loads(line) for line in open(PACKAGE / "data" / "val.jsonl")]


def test_prompt_hash_pinned():
    assert hashlib.sha256(router_v3.SYSTEM_PROMPT.encode()).hexdigest() == router_v3.SYSTEM_PROMPT_SHA256


@needs_package
def test_prompt_equals_training_file():
    assert router_v3.SYSTEM_PROMPT == (PACKAGE / "system_prompt_v3.md").read_text().strip()


@needs_package
def test_wire_is_byte_identical_to_every_val_row():
    """Same message/history/selection -> the app serializes exactly the user content the model was trained on,
    including available_sources order and the capability list."""
    rows = val_rows()
    assert len(rows) > 1000
    for row in rows:
        system, user, _ = row["messages"]
        assert system["content"] == router_v3.SYSTEM_PROMPT
        given = json.loads(user["content"])
        built = router_v3.payload(given["message"], given["history"], given["history_selection"], given["available_sources"],
                                  given["profile"])
        assert json.dumps(built, ensure_ascii=False, separators=(",", ":")) == user["content"]


@needs_package
def test_source_numbering_follows_the_newest_v3_convention():
    """All new v3 rows keep URLs as typed and must match exactly; only rows converted from the old v2 set
    (provenance 'release-v3 (router v2 plan) converted') stripped trailing punctuation."""
    raw = {r["row_id"]: r for r in map(json.loads, open(PACKAGE / "data" / "val_raw.jsonl"))}
    new_rows = old_mismatch = 0
    for row in val_rows():
        given = json.loads(row["messages"][1]["content"])
        same = router_v3.sources(given["message"], given["history"]) == given["available_sources"]
        converted = "converted" in str((raw.get(row["id"]) or {}).get("provenance", {}).get("source", ""))
        if converted:
            old_mismatch += not same
        else:
            new_rows += 1
            assert same, row["id"]
    assert new_rows > 500 and old_mismatch <= 20


@needs_package
def test_every_val_target_parses_and_converts_to_a_valid_v2_plan():
    failures = []
    for row in val_rows():
        given = json.loads(row["messages"][1]["content"])
        plan = router_v3.PlanV3.model_validate(json.loads(row["messages"][2]["content"]))
        try:
            validate_plan(router_v3.to_v2(plan), given["available_sources"])
        except ValueError as exc:
            failures.append(str(exc)[:80])
    # v3 allows a whole-document task without a discovery dependency; v2 rejects it -> retry, then Gemini fallback.
    assert len(failures) <= 0.01 * len(val_rows()), failures[:5]
    assert all("whole-document" in f for f in failures)


def test_assistant_view_from_stored_response():
    stored = {"status": "OK", "summary": "never shown", "citations": [
        {"source_url": "https://dtdh.hnue.edu.vn/1013/1", "document_title": "Quy chế đào tạo"},
        {"source_url": "https://dtdh.hnue.edu.vn/1013/1", "document_title": "Quy chế đào tạo"}],
        "presentation_blocks": [{"type": "source_table", "title": "Mẫu đơn hoãn thi", "source_url": "https://dtdh.hnue.edu.vn/1013/2"}],
        "tool_calls": [{"name": "search_official_documents", "arguments": {"query": "hoãn thi", "search_intent": "CONTENT"}},
                       {"name": "search_official_documents", "arguments": {"query": "mẫu đơn hoãn thi", "search_intent": "FORM"}}]}
    assert router_v3.assistant_view(stored) == {
        "tasks": [{"kind": "CONTENT", "request": "hoãn thi"}, {"kind": "FORM", "request": "mẫu đơn hoãn thi"}],
        "section_titles": ["Quy chế đào tạo"], "form_previews": ["Mẫu đơn hoãn thi"],
        "source_urls": ["https://dtdh.hnue.edu.vn/1013/1", "https://dtdh.hnue.edu.vn/1013/2"],
        "turn_state": {"response_status": "OK", "task_fulfilment": "COMPLETED"}}


def test_stored_v3_view_wins_and_keeps_clarifications():
    stored = {"status": "OK", "tool_calls": [{"name": "__dialogue__", "output": {"router_v3_view": {
        "tasks": [{"kind": "FORM", "request": "mẫu đơn"}], "clarifications": ["Bạn cần mẫu nào?"]}}}]}
    view = router_v3.assistant_view(stored)
    assert view["tasks"] == [{"kind": "FORM", "request": "mẫu đơn"}] and view["clarifications"] == ["Bạn cần mẫu nào?"]
    assert "summary" not in view


def test_full_history_drops_unpaired_and_memory_rows():
    messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": {"status": "OK"}},
                {"role": "assistant", "content": {"memory_kind": "conversation_summary"}}, {"role": "user", "content": "b"}]
    history = router_v3.full_history(messages)
    assert [(h["sequence"], h["role"]) for h in history] == [(1, "user"), (2, "assistant")]


def _pairs(n):
    return router_v3.renumber([[{"role": "user", "content": f"q{i}"},
                                {"role": "assistant", "content": {"tasks": [{"kind": "CONTENT", "request": f"r{i}"}]}}]
                               for i in range(n)])


def test_selection_keeps_all_under_budget_and_never_exceeds_it():
    count = lambda msgs: 100 * len(msgs)
    kept, info = router_v3.select("câu hỏi hiện tại dài đủ sáu từ", _pairs(3), budget=4500, tau=0.005, count_tokens=count)
    assert info["mode"] == "ALL" and len(kept) == 6
    kept, info = router_v3.select("câu hỏi hiện tại dài đủ sáu từ", _pairs(40), budget=4500, tau=0.005, count_tokens=count,
                                  score=lambda q, texts: [0.0] * len(texts))
    assert info["mode"] == "RERANKED" and count(kept) <= 4500 and [h["content"] for h in kept[-2:]][0] == "q39"


def test_reply_kinds_become_app_text_never_institutional_answers():
    plan = router_v3.PlanV3.model_validate({"version": 3, "tasks": [], "clarifications": [],
        "reply": {"kind": "UNSUPPORTED", "capability_ids": ["FILL_FORM"], "text": ""},
        "profile_updates": router_v3.EMPTY_PROFILE})
    assert router_v3.to_v2(plan)["conversation_reply"].startswith("App hiện chưa hỗ trợ: Điền sẵn")


def test_tuition_and_schedule_become_records_with_filters_kept():
    plan = router_v3.PlanV3.model_validate({"version": 3, "clarifications": [],
        "reply": {"kind": "NONE", "capability_ids": [], "text": ""}, "profile_updates": router_v3.EMPTY_PROFILE,
        "tasks": [{"id": "t1", "kind": "TUITION", "request": "tính học phí", "selected_source_indexes": [],
                   "scope": "SPECIFIC_QUESTION", "depends_on_task_ids": [],
                   "filters": {"cohort": "k74", "program": "sư phạm toán", "time_ref": None},
                   "catalog_request": None, "tuition": {"credits": 20, "add_credits": None}, "schedule": None}]})
    task = router_v3.to_v2(plan)["tasks"][0]
    assert task["kind"] == "RECORDS" and "k74" in task["request"] and "20 tín chỉ" in task["request"]


REAL_ASYNC, REAL_SYNC = httpx.AsyncClient, httpx.Client


@pytest.mark.asyncio
async def test_local_v3_call_uses_trained_prompt_no_schema_and_returns_v3_view(monkeypatch):
    seen = []

    def handler(request):
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1] * 10})
        body = json.loads(request.content)
        seen.append(body)
        plan = {"version": 3, "tasks": [{"id": "t1", "kind": "CONTENT", "request": "điều kiện hoãn thi",
                "selected_source_indexes": [], "scope": "SPECIFIC_QUESTION", "depends_on_task_ids": [],
                "filters": {"cohort": None, "program": None, "time_ref": None},
                "catalog_request": None, "tuition": None, "schedule": None}],
                "clarifications": [], "reply": {"kind": "NONE", "capability_ids": [], "text": ""},
                "profile_updates": router_v3.EMPTY_PROFILE}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                      "message": {"content": json.dumps(plan, ensure_ascii=False)}}]})

    monkeypatch.setattr(local_router.httpx, "AsyncClient", lambda **kw: REAL_ASYNC(**kw, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(local_router.httpx, "Client", lambda **kw: REAL_SYNC(**kw, transport=httpx.MockTransport(handler)))
    messages = [{"role": "user", "content": "lịch thi"}, {"role": "assistant", "content": {"status": "OK"}}]
    with TemporaryDirectory() as folder:
        token = Path(folder) / "t"
        token.write_text(secrets.token_hex(16))
        route, metrics = await local_router.route_local_conversation(
            "http://router.invalid", "m", "em muốn hoãn thi thì sao", messages, 5, token, contract="v3")
    body = seen[0]
    assert body["messages"][0]["content"] == router_v3.SYSTEM_PROMPT and "response_format" not in body
    user = json.loads(body["messages"][1]["content"])
    assert list(user) == ["message", "history", "history_selection", "available_sources", "profile", "app_capabilities"]
    assert user["history"][1]["content"]["turn_state"]["response_status"] == "OK"
    assert route.intent == "BUSINESS" and route.search_requests[0].query == "điều kiện hoãn thi"
    assert metrics["contract"] == "v3" and metrics["_v3_view"]["tasks"][0]["kind"] == "CONTENT"


def test_profile_is_carried_within_the_chat_but_not_shown_in_the_history_view():
    def turn(updates):
        return {"status": "OK", "tool_calls": [{"name": "__intent_route__", "output": {"router_v3_view": {
            "tasks": [{"kind": "CONTENT", "request": "x"}], **({"profile_updates": updates} if updates else {})}}}]}
    messages = [{"role": "user", "content": "e là k74 sư phạm toán"}, {"role": "assistant", "content": turn({"cohort": "k74", "program": "sư phạm toán"})},
                {"role": "user", "content": "à e học chất lượng cao"}, {"role": "assistant", "content": turn({"study_mode": "chất lượng cao"})},
                {"role": "user", "content": "nhầm, e k75"}, {"role": "assistant", "content": turn({"cohort": "k75"})}]
    assert router_v3.chat_profile(messages) == {"cohort": "k75", "program": "sư phạm toán", "study_mode": "chất lượng cao", "year": None}
    assert all("profile_updates" not in h["content"] for h in router_v3.full_history(messages) if h["role"] == "assistant")
    assert router_v3.chat_profile([]) == router_v3.EMPTY_PROFILE


def test_turn_view_keeps_only_stated_profile_fields():
    plan = router_v3.PlanV3.model_validate({"version": 3, "tasks": [], "clarifications": [],
        "reply": {"kind": "GREETING", "capability_ids": [], "text": ""},
        "profile_updates": {"cohort": "k74", "program": None, "study_mode": None, "year": None}})
    assert router_v3.turn_view(plan)["profile_updates"] == {"cohort": "k74"}
