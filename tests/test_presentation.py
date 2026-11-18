import pytest
from pydantic import ValidationError

from app.agents.presentation import build_presentation_blocks
from app.schemas import AdvisorResponse


def trace(name, data=None, *, status="OK", call_id=None, arguments=None,
          assumptions=None, warnings=None, missing_data=None, error=None):
    return {
        "call_id": call_id or f"call-{name}",
        "name": name,
        "arguments": arguments or {},
        "output": {
            "status": status,
            "data": data,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "missing_data": missing_data or [],
        },
        "error": error,
    }


@pytest.mark.parametrize(("tool_trace", "expected_types"), [
    (trace("get_class_schedule", {
        "classes": [{"course_code": "TEST101", "course_name": "Môn kiểm thử",
                     "date": "2026-09-23", "start_time": "08:00", "end_time": "09:50",
                     "room": "A1"}],
    }), {"timeline"}),
    (trace("calculate_tuition", {
        "quantity": "3", "unit_price": "100000", "total": "300000", "currency": "VND",
        "citation": {"document_title": "Học phí kiểm thử"},
        "citation_report": {"status": "VERIFIED"},
    }), {"metrics"}),
    (trace("search_official_documents", {
        "evidence": [{"citation": {"document_title": "Văn bản kiểm thử", "excerpt": "Nội dung",
                                  "section": "Điều 1", "retrieval_scores": {"reranker": 0.9}}}],
    }), {"table"}),
    (trace("list_knowledge_catalog", {
        "groups": [], "group": None, "query": "", "total_entries": 0, "total": 0,
        "page": 1, "page_size": 20, "pages": 0, "items": [],
    }), {"catalog"}),
])
def test_each_public_tool_has_a_deterministic_presentation(tool_trace, expected_types):
    blocks = build_presentation_blocks([tool_trace])
    assert expected_types.issubset({block.type for block in blocks})
    assert all(block.evidence_tool_call_ids == [tool_trace["call_id"]] for block in blocks)


@pytest.mark.parametrize(("status", "kwargs", "expected"), [
    ("OK", {}, "VERIFIED"),
    ("OK", {"warnings": ["Nguồn một phần"]}, "PARTIAL"),
    ("UNKNOWN", {"missing_data": ["Thiếu thông tin"]}, "UNKNOWN"),
    ("NEEDS_INPUT", {"missing_data": ["Cần ngày"]}, "NEEDS_INPUT"),
    ("ERROR", {"error": {"message": "Tool lỗi"}}, "FAILED"),
])
def test_presentation_states_are_explicit_and_never_make_empty_tables(status, kwargs, expected):
    data = None if status in {"NEEDS_INPUT", "ERROR"} else {
        "classes": [{"course_code": "TEST101", "course_name": "Môn kiểm thử",
                     "date": "2026-09-23", "start_time": "08:00", "end_time": "09:50"}],
    }
    blocks = build_presentation_blocks([trace("get_class_schedule", data, status=status, **kwargs)])
    assert any(block.status == expected for block in blocks)
    assert not any(block.type == "table" and not block.rows for block in blocks)
    if status in {"NEEDS_INPUT", "ERROR"}:
        assert [block.type for block in blocks] == ["notice"]


@pytest.mark.parametrize("name", [
    "get_academic_status", "lookup_academic_rules", "check_graduation_progress",
    "calculate_gpa", "restore_transcript_revision",
])
def test_retired_tools_do_not_create_presentation_blocks(name):
    assert build_presentation_blocks([trace(name, {"courses": []}, warnings=["Old evidence"])]) == []


def test_response_rejects_presentation_evidence_that_does_not_exist():
    presentation = build_presentation_blocks([trace("get_class_schedule", {
        "classes": [{"course_code": "TEST101", "date": "2026-09-23"}],
    }, call_id="missing-call")])
    with pytest.raises(ValidationError):
        AdvisorResponse(
            status="OK", intent="test", summary="Test", request_id="req", session_id="session",
            presentation_blocks=presentation,
        )
