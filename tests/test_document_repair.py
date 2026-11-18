import asyncio
import inspect
import json
from copy import deepcopy
from time import perf_counter
from uuid import uuid4

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from tests.test_document_synthesis import trace
from tests.test_rag_chat import db_session, settings


def point(question="Thời hạn xử lý", content="Hồ sơ được xử lý trong 15 ngày.", **changes):
    return {"question": question, "content": content, "source_id": "S1",
            "paragraph_ids": ["P1"], **changes}


def correction(point_index=0, **changes):
    return {"point_index": point_index, "source_id": "S1", "paragraph_ids": ["P1"], **changes}


@pytest.fixture
def synthesis_app(monkeypatch, tmp_path):
    config = settings(tmp_path / "unused.sqlite3")
    original = trace("Hồ sơ được xử lý trong 15 ngày.\n\nSinh viên nộp tại Văn phòng khoa.")
    preview = {"table_id": "selected", "title": "Ảnh nguồn",
               "images": [{"url": "/api/knowledge/assets/" + "a" * 64 + ".png",
                           "pdf_page": 1, "role": "TABLE_AND_CAPTION"}]}
    original["output"]["reference_links"][0]["metadata"]["reviewed_source"] = {"table_preview": preview}
    calls, sessions = [], []
    results = []
    review_result = None
    route_result = {"intent": "BUSINESS"}

    class Model:
        constructor_options = []

        def __init__(self, **kwargs):
            self.constructor_options.append(kwargs)

        def with_structured_output(self, schema, method=None):
            if schema.__name__ in {"DocumentAnswer", "DocumentImageAnswer", "DocumentRepair", "DocumentReview"}:
                assert method == "json_schema"
            class Invoker:
                async def ainvoke(self, messages):
                    if schema.__name__ == "DialogueRoute":
                        return route_result
                    if schema.__name__ == "ExecutionPlanProposal":
                        return {"steps": [{"id": "source", "tool": "search_official_documents",
                                           "arguments": {"query": "hồ sơ"}}]}
                    assert schema.__name__ in {"DocumentAnswer", "DocumentImageAnswer", "DocumentRepair", "DocumentReview"}
                    calls.append(messages)
                    payload = json.loads(messages[1].content)
                    result = ({"checks": [{"point_index": i, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}
                        for i in range(len(payload["draft"]["points"]))]} if review_result is None else review_result) \
                        if schema.__name__ == "DocumentReview" else results.pop(0)
                    if callable(result):
                        result = result(messages)
                    if inspect.isawaitable(result):
                        result = await result
                    if isinstance(result, BaseException):
                        raise result
                    return deepcopy(result)
            return Invoker()

    import langchain_google_genai
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", Model)
    monkeypatch.setattr(advisor, "get_settings", lambda: config)

    def execute(**kwargs):
        item = deepcopy(original) | {"call_id": kwargs["call_id"], "arguments": kwargs["arguments"],
                                     "request_id": kwargs["request_id"]}
        session_store.add_trace(kwargs["session_id"], item)
        return item["output"], item

    monkeypatch.setattr(advisor, "execute_tool", execute)

    async def run(*outputs, review=None, route=None, message="Thời hạn xử lý và nơi nộp hồ sơ?", history=None):
        nonlocal review_result, route_result
        review_result = review
        route_result = route or {"intent": "BUSINESS"}
        results.extend(outputs)
        session_id = "repair-" + uuid4().hex
        sessions.append(session_id)
        if history:
            session_store.create(session_id)
            for index in range(0, len(history), 2):
                session_store.add_exchange(session_id, history[index]['content'], history[index + 1]['content'])
        with db_session() as db:
            return await advisor.answer(message, None, db, session_id)

    yield run, calls, config
    for session_id in sessions:
        session_store.delete(session_id)


def audit(response):
    return next(item["output"]["data"] for item in response.tool_calls
                if item["name"] == "__document_synthesis__")


@pytest.mark.asyncio
async def test_valid_draft_uses_initial_and_review_calls_but_no_repair(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"points": [point()]})
    assert len(calls) == 2
    assert audit(response)["review"] == {"attempts": 1, "status": "REVIEWED", "source_ids": ["S1"]}
    assert audit(response)["repair"] == {"attempts": 0, "status": "NOT_NEEDED", "rejected_points": []}
    assert "15 ngày" in response.sections[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"source_id": "S999"}, {"paragraph_ids": ["P999"]}, {"paragraph_ids": []},
])
async def test_bad_binding_is_repaired_once_without_rewriting_content(synthesis_app, bad):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(**bad)]}, {"points": [correction()]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["attempts"] == 1
    assert result["repair"]["status"] == "REPAIRED"
    assert result["unsupported_points"] == 0 and result["remaining_rejected_points"] == []
    assert result["rejected_points"][0]["paragraph_ids"] == bad.get("paragraph_ids", ["P1"])
    assert "15 ngày" in response.sections[0].content and response.status != "OK"
    repair_payload = json.loads(calls[2][1].content)
    assert repair_payload["rejected_points"][0]["point_index"] == 0
    assert repair_payload["rejected_points"][0]["point"]["question"] == "Thời hạn xử lý"
    assert "sources" in repair_payload and "available_images" not in repair_payload
    assert '"content"' not in json.dumps(result) and "15 ngày" not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", [
    {"paragraph_ids": ["P1", "P2"]},
    {"paragraph_ids": ["P2"], "additional_sources": [{"source_id": "S1", "paragraph_ids": ["P1"]}]},
])
async def test_number_repair_adds_provided_support_and_keeps_original_claim(synthesis_app, binding):
    run, calls, _ = synthesis_app
    original = point(paragraph_ids=["P2"])
    response = await run({"points": [original]}, {"points": [correction(**binding)]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "REPAIRED"
    assert result["rejected_points"][0]["reason"] == "UNSUPPORTED_NUMBER"
    assert response.sections[0].title == original["question"]
    assert response.sections[0].content == "Theo nguồn đã lưu: " + original["content"]


@pytest.mark.asyncio
async def test_fabricated_number_cannot_be_rewritten_into_a_supported_number(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(content="Hồ sơ được xử lý trong 999 ngày.")]},
                         {"points": [correction(paragraph_ids=["P1", "P2"])]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "REJECTED"
    assert result["repair"]["rejected_points"][0]["reason"] == "UNSUPPORTED_NUMBER"
    assert result["unsupported_points"] == 1 and response.status == "UNKNOWN"
    assert not any("999 ngày" in section.content or "15 ngày" in section.content for section in response.sections)
    assert any("Thời hạn xử lý" in section.items for section in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    RuntimeError("503 service unavailable"), RuntimeError("429 quota"),
    RuntimeError("403 permission denied"), {"invalid": "schema"},
])
async def test_failed_repair_keeps_original_supported_content_and_unavailable_label(synthesis_app, failure):
    run, calls, _ = synthesis_app
    accepted = point("Nơi nộp", "Nộp tại Văn phòng khoa.", paragraph_ids=["P2"])
    response = await run({"points": [accepted, point(paragraph_ids=["P999"])]}, failure)
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "FAILED"
    assert response.sections[0].content == "Theo nguồn đã lưu: Nộp tại Văn phòng khoa."
    assert any("Thời hạn xử lý" in section.items for section in response.sections)
    assert result["unsupported_points"] == 1
    assert result["remaining_rejected_points"] == [
        {"source_id": "S1", "paragraph_ids": ["P999"], "reason": "UNKNOWN_PARAGRAPH"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("binding,reason", [
    (correction(paragraph_ids=["P999"]), "UNKNOWN_PARAGRAPH"),
    (correction(source_id="S1,S2"), "UNKNOWN_SOURCE"),
])
async def test_invalid_repair_is_not_accepted(synthesis_app, binding, reason):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(paragraph_ids=["P999"])]},
                         {"points": [binding]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "REJECTED"
    assert result["repair"]["rejected_points"][0]["reason"] == reason
    assert response.status == "UNKNOWN" and response.citations == []
    assert any("Thời hạn xử lý" in section.items for section in response.sections)
    assert not any("999 ngày" in section.content for section in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"question": "Một yêu cầu mới"},
    {"content": "Nộp tại Văn phòng khoa."}, {"point": point()}])
async def test_repair_cannot_supply_new_question_or_content(synthesis_app, extra):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(paragraph_ids=["P999"])]},
                         {"points": [correction(**extra)]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "FAILED"
    assert result["repair"]["error_type"] == "ValidationError"
    assert result["unsupported_points"] == 1
    assert any("Thời hạn xử lý" in section.items for section in response.sections)
    assert not any("15 ngày" in section.content or "Văn phòng khoa" in section.content for section in response.sections)
    assert not any(section.title == "Một yêu cầu mới" for section in response.sections)


@pytest.mark.asyncio
async def test_unknown_repair_index_is_not_accepted(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(paragraph_ids=["P999"])]},
                         {"points": [correction(point_index=5)]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "REJECTED"
    assert result["repair"]["rejected_points"][0]["reason"] == "UNEXPECTED_POINT_INDEX"
    assert result["unsupported_points"] == 1 and response.citations == []
    assert any("Thời hạn xử lý" in section.items for section in response.sections)


@pytest.mark.asyncio
async def test_duplicate_repair_index_cannot_hide_another_rejected_point(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(paragraph_ids=["P999"]),
                                    point(question="Nơi nộp", source_id="S999")]},
                         {"points": [correction(), correction(paragraph_ids=["P2"])]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "PARTIAL"
    assert result["repair"]["rejected_points"][0]["reason"] == "UNEXPECTED_POINT_INDEX"
    assert result["unsupported_points"] == 1
    assert result["remaining_rejected_points"] == [
        {"source_id": "S999", "paragraph_ids": ["P1"], "reason": "UNKNOWN_SOURCE"}]
    assert sum("15 ngày" in section.content for section in response.sections) == 1
    assert not any("Văn phòng khoa" in section.content for section in response.sections)
    assert any("Nơi nộp" in section.items for section in response.sections)


@pytest.mark.asyncio
async def test_repair_preserves_accepted_points_and_images(synthesis_app):
    run, calls, _ = synthesis_app
    accepted = point("Nơi nộp", "Nộp tại Văn phòng khoa.", paragraph_ids=["P2"])
    response = await run({"points": [accepted, point(paragraph_ids=["P999"])], "image_source_ids": ["S1"]},
        {"points": [correction()]})
    result = audit(response)
    assert len(calls) == 3
    assert result["repair"]["status"] == "REPAIRED"
    assert response.sections[0].content == "Theo nguồn đã lưu: Nộp tại Văn phòng khoa."
    assert result["image_source_ids"] == ["S1"]
    assert len([block for block in response.presentation_blocks if block.type == "source_table"]) == 1
    repair_payload = json.loads(calls[2][1].content)
    assert [item["point"]["question"] for item in repair_payload["rejected_points"]] == ["Thời hạn xử lý"]
    assert [item["point_index"] for item in repair_payload["rejected_points"]] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"image_source_ids": ["S999"]}, {"unanswered": ["Ý mới"]}])
async def test_extra_repair_outputs_reject_schema_and_preserve_originals(synthesis_app, extra):
    run, calls, _ = synthesis_app
    accepted = point("Nơi nộp", "Nộp tại Văn phòng khoa.", paragraph_ids=["P2"])
    response = await run({"points": [accepted, point(paragraph_ids=["P999"])], "image_source_ids": ["S1"]},
                         {"points": [correction()], **extra})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "FAILED"
    assert result["repair"]["error_type"] == "ValidationError"
    assert response.sections[0].content == "Theo nguồn đã lưu: Nộp tại Văn phòng khoa."
    assert result["image_source_ids"] == ["S1"] and result["unsupported_points"] == 1
    assert len([block for block in response.presentation_blocks if block.type == "source_table"]) == 1
    assert any("Thời hạn xử lý" in section.items for section in response.sections)
    assert not any("Ý mới" in section.items or section.title == "Ý mới" for section in response.sections)


@pytest.mark.asyncio
async def test_one_correction_does_not_hide_another_rejected_point_with_same_label(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(paragraph_ids=["P999"]), point(source_id="S999")]},
                         {"points": [correction()]})
    result = audit(response)
    assert len(calls) == 3 and result["repair"]["status"] == "PARTIAL"
    assert result["unsupported_points"] == 1
    assert result["remaining_rejected_points"] == [
        {"source_id": "S999", "paragraph_ids": ["P1"], "reason": "UNKNOWN_SOURCE"}]
    assert any("Thời hạn xử lý" in section.items for section in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [{"question": "Đọc https://example.test/source"},
    {"content": "Xem https://example.test/invented"}])
async def test_url_in_immutable_text_is_not_sent_for_unrepairable_retry(synthesis_app, changes):
    run, calls, _ = synthesis_app
    response = await run({"points": [point(**changes)]})
    output = next(item["output"] for item in response.tool_calls if item["name"] == "__document_synthesis__")
    result = output["data"] or output
    assert len(calls) == 2 and result["repair"]["attempts"] == 0
    assert result["repair"]["status"] == "NOT_ELIGIBLE"
    assert result["rejected_points"][0]["reason"] == "MODEL_URL"
    assert not any(section.title == "Đọc https://example.test/source" for section in response.sections)


def test_correction_schema_only_allows_bindings_with_bounded_additional_support():
    from pydantic import ValidationError
    from app.services.document_synthesis import DocumentCorrection
    schema = DocumentCorrection.model_json_schema()
    assert set(schema["properties"]) == {"point_index", "source_id", "paragraph_ids", "additional_sources"}
    assert "maxItems" not in schema["properties"]["additional_sources"]
    with pytest.raises(ValidationError):
        DocumentCorrection.model_validate(correction(additional_sources=[
            {"source_id": "S1", "paragraph_ids": ["P1"]}] * 128))


@pytest.mark.asyncio
async def test_initial_and_repair_share_one_deadline(synthesis_app):
    run, calls, config = synthesis_app
    config.gemini_final_timeout_seconds = .08
    started = None

    async def initial(messages):
        nonlocal started
        started = perf_counter()
        await asyncio.sleep(.05)
        return {"points": [point("Nơi nộp", "Nộp tại Văn phòng khoa.", paragraph_ids=["P2"]),
                           point(paragraph_ids=["P999"])]}

    async def blocked(messages):
        await asyncio.Event().wait()

    response = await run(initial, blocked)
    elapsed = perf_counter() - started
    assert len(calls) == 3 and audit(response)["repair"]["status"] == "TIMEOUT"
    assert elapsed < .15
    assert response.sections[0].title == "Nơi nộp"


@pytest.mark.asyncio
async def test_repair_is_skipped_when_review_uses_up_deadline(synthesis_app, monkeypatch):
    run, calls, _ = synthesis_app
    offset = 0
    monkeypatch.setattr(advisor, "perf_counter", lambda: perf_counter() + offset)

    def review(messages):
        nonlocal offset
        offset = 20
        return {"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}]}

    response = await run({"points": [point(paragraph_ids=["P999"])]}, review=review)
    assert len(calls) == 2
    assert audit(response)["repair"] == {"attempts": 0, "status": "NO_BUDGET", "rejected_points": []}


@pytest.mark.asyncio
async def test_cancellation_during_repair_propagates_and_stops_model(synthesis_app):
    run, calls, _ = synthesis_app
    entered, stopped = asyncio.Event(), asyncio.Event()

    async def blocked(messages):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    pending = asyncio.create_task(run({"points": [point(paragraph_ids=["P999"])]}, blocked))
    await asyncio.wait_for(entered.wait(), 1)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(calls) == 3 and stopped.is_set()
