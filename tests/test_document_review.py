import asyncio
import json
from time import perf_counter

import pytest

from tests.test_document_repair import audit, point, synthesis_app


def synthesis_output(response):
    return next(item["output"] for item in response.tool_calls if item["name"] == "__document_synthesis__")


@pytest.mark.asyncio
async def test_judge_drops_unsupported_point_and_preserves_accepted_content_images_and_cites(synthesis_app):
    run, calls, _ = synthesis_app
    unchecked = point(content="Hồ sơ tự động được duyệt mà không cần nộp.")
    accepted = point(question="Nơi nộp", content="Sinh viên nộp tại Văn phòng khoa.", paragraph_ids=["P2"])
    response = await run({"points": [unchecked, accepted], "image_source_ids": ["S1"]},
        review={"checks": [{"point_index": 1, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}, {"point_index": 0, "supported": False, "reason": "Khẳng định tự động duyệt không có trong nguồn giả lập."}]})
    result = audit(response)
    assert len(calls) == 2 and result["review"] == {
        "attempts": 1, "status": "REVIEWED", "source_ids": ["S1"]}
    assert result["repair"]["attempts"] == 0
    assert response.sections[0].title == accepted["question"]
    assert response.sections[0].content == "Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa."
    assert response.sections[0].evidence_tool_call_ids
    assert any(unchecked["question"] in section.items for section in response.sections)
    assert not any(unchecked["content"] in section.content for section in response.sections)
    assert any("https://dtdh.hnue.edu.vn/1014/123" in section.items for section in response.sections)
    assert result["image_source_ids"] == ["S1"]
    assert len([block for block in response.presentation_blocks if block.type == "source_table"]) == 1
    payload = json.loads(calls[1][1].content)
    assert payload["question"] == "Thời hạn xử lý và nơi nộp hồ sơ?"
    assert payload["draft"]["points"][0]["content"] == unchecked["content"]
    assert payload["sources"][0]["paragraphs"][1]["text"] == "Sinh viên nộp tại Văn phòng khoa."
    assert "source_outline" in payload and "coverage" in payload
    assert set(result["review"]) == {"attempts", "status", "source_ids"}
    import langchain_google_genai
    judge_options = langchain_google_genai.ChatGoogleGenerativeAI.constructor_options[-1]
    assert judge_options["thinking_level"] == "high" and judge_options["max_retries"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("judgment", [
    {"checks": []},
    {"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}, {"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}]},
    {"checks": [{"point_index": 5, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}]},
    {"checks": [{"point_index": 6, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}]},
    {"checks": [{"point_index": 0, "supported": "true"}]},
    {"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}], "points": [point()]},
])
async def test_incomplete_duplicate_out_of_range_or_rewritten_judgments_fail_closed(synthesis_app, judgment):
    run, calls, _ = synthesis_app
    unchecked = point(content="Nhận định chưa được đối chiếu.")
    response = await run({"points": [unchecked]}, review=judgment)
    output = synthesis_output(response)
    assert len(calls) == 2 and output["status"] == "REJECTED"
    assert output["review"]["status"] == "FAILED"
    assert not any(unchecked["content"] in section.content for section in response.sections)


@pytest.mark.asyncio
async def test_search_judgment_cannot_add_unrequested_missing_topics(synthesis_app):
    run, _, _ = synthesis_app
    response = await run({"points": [point()]},
        review={"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}], "missing_topics": ["Chủ đề không được hỏi"]})
    assert audit(response)["review"]["status"] == "REVIEWED"
    assert not any("Chủ đề không được hỏi" in section.items for section in response.sections)


@pytest.mark.asyncio
async def test_overview_exposes_missing_group_without_rewriting_accepted_point(synthesis_app):
    run, _, _ = synthesis_app
    source_url = "https://dtdh.hnue.edu.vn/1014/123"
    response = await run({"points": [point()]},
        route={"intent": "BUSINESS", "search_queries": ["Tóm tắt nguồn"],
               "source_urls": [source_url], "source_mode": "OVERVIEW", "presentation": "TEXT"},
        message="Tóm tắt " + source_url,
        review={"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}], "missing_topics": ["Nơi nộp hồ sơ"]})
    assert response.sections[0].content == "Theo nguồn đã lưu: Hồ sơ được xử lý trong 15 ngày."
    assert any("Nơi nộp hồ sơ" in section.items for section in response.sections)
    assert audit(response)["review"]["status"] == "REVIEWED"


@pytest.mark.asyncio
async def test_overview_missing_topic_cannot_inject_model_url(synthesis_app):
    run, _, _ = synthesis_app
    source_url = "https://dtdh.hnue.edu.vn/1014/123"
    response = await run({"points": [point()]},
        route={"intent": "BUSINESS", "search_queries": ["Tóm tắt nguồn"],
               "source_urls": [source_url], "source_mode": "OVERVIEW", "presentation": "TEXT"},
        message="Tóm tắt " + source_url,
        review={"checks": [{"point_index": 0, "supported": True, "reason": "Nội dung khớp đoạn nguồn giả lập được cấp."}],
                "missing_topics": ["Mở https://example.test/invented"]})
    assert synthesis_output(response)["status"] == "REJECTED"
    assert not any("https://example.test/invented" in str(section.model_dump()) for section in response.sections)


def test_missing_topic_labels_are_bounded():
    from pydantic import ValidationError
    from app.services.document_synthesis import DocumentReview
    with pytest.raises(ValidationError):
        DocumentReview(checks=[], missing_topics=["x" * 181])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("503 service unavailable"), RuntimeError("429 quota"),
    RuntimeError("403 permission denied"), {"invented": "schema"}])
async def test_review_failure_does_not_serve_unchecked_draft_or_retry(synthesis_app, failure):
    run, calls, _ = synthesis_app
    unchecked = point(content="Tất cả sinh viên được tự động duyệt và hoàn tiền.")
    response = await run({"points": [unchecked]}, review=failure)
    output = synthesis_output(response)
    assert len(calls) == 2 and output["status"] == "REJECTED"
    assert output["review"] == {"attempts": 1, "status": "FAILED", "source_ids": []}
    assert "repair" not in output
    assert not any(unchecked["content"] in section.content for section in response.sections)
    assert response.status != "OK"
    assert any("https://dtdh.hnue.edu.vn/1014/123" in section.items for section in response.sections)


@pytest.mark.asyncio
async def test_initial_and_review_share_deadline_and_timeout_keeps_unchecked_text_hidden(synthesis_app):
    run, calls, config = synthesis_app
    config.gemini_final_timeout_seconds = .08
    started = None
    stopped = asyncio.Event()
    unchecked = point(content="Không cần nộp hồ sơ, trường tự động giải quyết.")

    async def initial(messages):
        nonlocal started
        started = perf_counter()
        await asyncio.sleep(.05)
        return {"points": [unchecked]}

    async def blocked(messages):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    response = await run(initial, review=blocked)
    output = synthesis_output(response)
    assert len(calls) == 2 and stopped.is_set()
    assert perf_counter() - started < .15
    assert output["status"] == "REJECTED" and output["review"]["status"] == "TIMEOUT"
    assert not any(unchecked["content"] in section.content for section in response.sections)


@pytest.mark.asyncio
async def test_image_only_draft_does_not_make_review_call(synthesis_app):
    run, calls, _ = synthesis_app
    response = await run({"image_source_ids": ["S1"]}, review=RuntimeError("must not run"))
    assert len(calls) == 1
    assert audit(response)["review"] == {"attempts": 0, "status": "NOT_NEEDED", "source_ids": []}
    assert len([block for block in response.presentation_blocks if block.type == "source_table"]) == 1


@pytest.mark.asyncio
async def test_cancellation_during_review_propagates_and_stops_model(synthesis_app):
    run, calls, _ = synthesis_app
    entered, stopped = asyncio.Event(), asyncio.Event()

    async def blocked(messages):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    pending = asyncio.create_task(run({"points": [point()]}, review=blocked))
    await asyncio.wait_for(entered.wait(), 1)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(calls) == 2 and stopped.is_set()
