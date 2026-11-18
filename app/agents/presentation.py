"""Deterministic presentation blocks built only from verified tool outputs.

The final language model may explain evidence in ``AdvisorSection`` objects,
but it never chooses table rows, metric values, or status badges.  This module
owns that presentation layer so every displayed value remains traceable to a
real tool call.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from app.schemas import (
    AdvisorKeyValueBlock,
    AdvisorKeyValueItem,
    AdvisorMetricItem,
    AdvisorMetricsBlock,
    AdvisorNoticeBlock,
    AdvisorPresentationBlock,
    AdvisorTableBlock,
    AdvisorTableColumn,
    AdvisorTableRow,
    AdvisorTimelineBlock,
    AdvisorTimelineItem,
)
from app.schemas.api import AdvisorCatalogBlock, AdvisorSourceTableBlock


STATUS_LABELS = {
    "PASSED": "Đã đạt",
    "FAILED": "Chưa đạt",
    "IN_PROGRESS": "Đang học",
    "AWAITING_GRADE": "Chờ điểm",
    "NOT_TAKEN": "Chưa học",
    "UNKNOWN": "Chưa xác định",
    "COMPLETED": "Hoàn thành",
    "INCOMPLETE": "Còn thiếu",
    "FEASIBLE": "Khả thi về mặt tính toán",
    "INFEASIBLE": "Không khả thi trong kịch bản",
    "ALREADY_ACHIEVED": "Đã đạt mục tiêu",
    "AVAILABLE": "Đã có nguồn",
    "PARTIAL": "Nguồn một phần",
    "MISSING": "Chưa có nguồn",
}

def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _number(value: Any, digits: int = 2, suffix: str = "") -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    rounded = round(float(value), digits)
    if digits == 0 or rounded.is_integer():
        text = str(int(rounded))
    else:
        text = f"{rounded:.{digits}f}".rstrip("0").rstrip(".")
    return f"{text}{suffix}"


def _text(value: Any, labels: bool = False) -> str:
    if value is None or value == "":
        return "—"
    raw = str(value)
    return STATUS_LABELS.get(raw, raw.replace("_", " ").title()) if labels else raw


def _vnd(value: Any) -> str:
    """Format already-validated Decimal data without converting it to float."""
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return "—"
    if not amount.is_finite():
        return "—"
    return f"{amount:,.0f} VND" if amount == amount.to_integral_value() else f"{amount} VND"


def _visible_issue(value: Any) -> str:
    return (str(value)
            .replace("curriculum_id", "chương trình đào tạo")
            .replace("LATEST/HIGHEST", "quy định thay điểm khi học lại/học cải"))


def _tool_status(trace: dict[str, Any]) -> str:
    output = trace.get("output") or {}
    status = str(output.get("status") or "ERROR")
    if status in {"ERROR", "INVALID_ARGUMENTS"}:
        return "FAILED"
    if status in {"NEEDS_INPUT", "NOT_FOUND", "CONFLICT"}:
        return "NEEDS_INPUT"
    if status in {"UNKNOWN", "UNSUPPORTED"}:
        return "UNKNOWN"
    if output.get("missing_data") or output.get("warnings") or output.get("assumptions"):
        return "PARTIAL"
    return "VERIFIED"


def _base(trace: dict[str, Any], kind: str, title: str, description: str | None = None) -> dict[str, Any]:
    return {
        "block_id": f"{trace['call_id']}:{kind}",
        "title": title,
        "description": description,
        "status": _tool_status(trace),
        "evidence_tool_call_ids": [trace["call_id"]],
    }


def _schedule(trace: dict[str, Any]) -> list[AdvisorPresentationBlock]:
    data = ((trace.get("output") or {}).get("data") or {})
    classes = data.get("classes") or []
    if len(classes) == 1:
        row = classes[0]
        return [AdvisorTimelineBlock(
            **_base(trace, "timeline", "Buổi học sắp tới"),
            events=[AdvisorTimelineItem(
                title=" · ".join(item for item in (row.get("course_code"), row.get("course_name")) if item),
                date=row.get("date"),
                time=(f"{row.get('start_time')}–{row.get('end_time')}"
                      if row.get("start_time") and row.get("end_time") else None),
                detail=f"Phòng {row.get('room') or 'chưa rõ'}",
                meta=[item for item in (
                    f"Lớp {row['class_code']}" if row.get("class_code") else None,
                    f"GV {row['instructor']}" if row.get("instructor") else None,
                ) if item],
            )],
        )]
    if len(classes) > 1:
        return [AdvisorTableBlock(
            **_base(trace, "classes", "Lịch học"),
            columns=[
                AdvisorTableColumn(key="date", label="Ngày"),
                AdvisorTableColumn(key="time", label="Giờ"),
                AdvisorTableColumn(key="course", label="Học phần"),
                AdvisorTableColumn(key="room", label="Phòng"),
            ],
            rows=[AdvisorTableRow(values={
                "date": _text(row.get("date")),
                "time": (f"{row.get('start_time')}–{row.get('end_time')}"
                         if row.get("start_time") and row.get("end_time") else "—"),
                "course": " · ".join(item for item in (row.get("course_code"), row.get("course_name")) if item),
                "room": _text(row.get("room")),
            }) for row in classes],
        )]
    return []


def _official_documents(trace: dict[str, Any]) -> list[AdvisorPresentationBlock]:
    from app.services.knowledge_navigation import (
        trusted_source_reference, is_form_query, form_query_count, is_procedure_query,
        source_scope_identifiers, is_preview_query, _identifier_groups, _fold,
    )
    image_blocks = []
    seen = set()
    output = trace.get("output") or {}
    query = str((trace.get("arguments") or {}).get("query") or "")
    file_budget = 2 if form_query_count(query) > 1 else 1 if (is_form_query(query) or is_procedure_query(query) or is_preview_query(query)) else None
    files_presented = 0
    requested = _identifier_groups(_fold(query))
    scoped_guides = []
    for reference in output.get("reference_links") or []:
        source = (reference.get("metadata", {}).get("reviewed_source") or {})
        known = source_scope_identifiers(reference)
        if (source.get("table_preview") or {}).get("preview_kind") == "PROCEDURE" and any(
                values & known.get(prefix, set()) for prefix, values in requested.items()):
            scoped_guides.append(reference)
    if output.get("status") == "NEEDS_REVIEW":
        for reference in output.get("reference_links") or []:
            if not trusted_source_reference(reference):
                continue
            selection = (reference.get("metadata") or {}).get("retrieval_selection") or {}
            if (selection.get("strategy") == "ranked-form-candidate"
                    and selection.get("image_review_status") != "SUPPORTED"):
                continue
            source = (reference.get("metadata") or {}).get("reviewed_source") or {}
            preview = source.get("table_preview")
            if not preview or preview.get("table_id") in seen:
                continue
            if file_budget is not None and files_presented >= file_budget:
                continue
            seen.add(preview["table_id"])
            preview_kind = preview.get("preview_kind")
            # A selected form keeps its images even when the question asks
            # about policy rather than explicitly requesting a template.
            if preview_kind == "PROCEDURE" and not (
                    is_form_query(query) or is_procedure_query(query) or is_preview_query(query)):
                continue
            if preview_kind == "PROCEDURE" and scoped_guides and reference not in scoped_guides:
                continue
            files_presented += 1
            label = ("hướng dẫn" if preview_kind == "PROCEDURE" else "biểu mẫu và hướng dẫn"
                     if preview_kind == "FORM_WITH_INSTRUCTIONS" else "biểu mẫu" if preview_kind == "FORM" else "bảng")
            description = f"Ảnh đầy đủ theo thứ tự đọc của {label}."
            if preview.get("warnings"):
                description += " " + " ".join(preview["warnings"])
            image_blocks.append(AdvisorSourceTableBlock(
                block_id=f"{trace['call_id']}:source-table:{preview['table_id']}",
                title=preview["title"], status="PARTIAL",
                description=description,
                evidence_tool_call_ids=[trace["call_id"]],
                table_id=preview["table_id"], source_url=reference["source_url"], images=preview["images"],
            ))
    data = ((trace.get("output") or {}).get("data") or {})
    rows = []
    for item in data.get("evidence") or []:
        citation = item.get("citation") or {}
        if not citation.get("document_title") or not citation.get("excerpt"):
            continue
        scores = citation.get("retrieval_scores") or {}
        score = next((scores[key] for key in ("reranker", "rrf", "vector", "bm25")
                      if scores.get(key) is not None), None)
        location = " · ".join(part for part in (
            str(citation.get("section")) if citation.get("section") else "",
            f"trang {citation['page']}" if citation.get("page") is not None else "",
        ) if part)
        rows.append(AdvisorTableRow(values={
            "document": _text(citation.get("document_title")),
            "location": location or "—",
            "score": _number(score, 4),
        }))
    if not rows:
        return image_blocks
    return [*image_blocks, AdvisorTableBlock(
        **_base(trace, "documents", "Nguồn tài liệu đã xác minh", "Trích đoạn nguyên văn xuất hiện trong phần trả lời."),
        columns=[
            AdvisorTableColumn(key="document", label="Tài liệu"),
            AdvisorTableColumn(key="location", label="Vị trí"),
            AdvisorTableColumn(key="score", label="Điểm truy xuất", align="right"),
        ],
        rows=rows,
    )]


def _tuition(trace: dict[str, Any]) -> list[AdvisorPresentationBlock]:
    output = trace.get("output") or {}
    data = output.get("data") or {}
    report = data.get("citation_report") or {}
    verified = output.get("status") == "OK" and report.get("status") == "VERIFIED"
    # NEEDS_REVIEW with a figure: rate copied from a notice whose metadata is not reviewed yet.
    unreviewed = output.get("status") == "NEEDS_REVIEW" and report.get("status") in ("VERIFIED", "UNKNOWN")
    if not (verified or unreviewed):
        return []
    required = ("quantity", "unit_price", "total", "currency", "citation")
    if any(data.get(field) in (None, "") for field in required):
        return []
    citation = data.get("citation") or {}
    description = citation.get("document_title")
    title = "Ước tính học phí" if verified else "Ước tính học phí (nguồn chưa duyệt)"
    price_label = "Đơn giá đã audit" if verified else "Đơn giá theo thông báo"
    if data.get("school_year"):
        price_label += f" năm học {data['school_year']}"
    return [AdvisorMetricsBlock(
        **_base(trace, "tuition", title, description),
        metrics=[
            AdvisorMetricItem(label="Tổng ước tính", value=_vnd(data.get("total")), emphasis=True),
            AdvisorMetricItem(label=price_label, value=_vnd(data.get("unit_price"))),
            AdvisorMetricItem(label="Số tín chỉ", value=_text(data.get("quantity"))),
        ],
    )]


def _catalog(trace: dict[str, Any]) -> list[AdvisorPresentationBlock]:
    data = (trace.get("output") or {}).get("data")
    if not data:
        return []
    return [AdvisorCatalogBlock(**_base(trace, "catalog", "Danh mục tài liệu"), catalog=data)]


CONVERTERS = {
    "list_knowledge_catalog": _catalog,
    "get_class_schedule": _schedule,
    "search_official_documents": _official_documents,
    "calculate_tuition": _tuition,
}


def _notice(trace: dict[str, Any]) -> AdvisorNoticeBlock | None:
    output = trace.get("output") or {}
    missing = output.get("missing_data") or []
    warnings = output.get("warnings") or []
    assumptions = output.get("assumptions") or []
    error = trace.get("error")
    items = _unique(_visible_issue(item) for item in [*missing, *warnings, *assumptions])
    if error:
        message = error.get("message") if isinstance(error, dict) else str(error)
        items = _unique([message, *items])
    status = _tool_status(trace)
    if not items and status not in {"FAILED", "NEEDS_INPUT", "UNKNOWN"}:
        return None
    if status == "FAILED":
        title, content, tone = "Không thể xử lý dữ liệu", "Công cụ không tạo dữ liệu trình bày.", "error"
    elif status == "NEEDS_INPUT":
        title, content, tone = "Cần bổ sung dữ liệu", "Bổ sung các dữ liệu dưới đây trước khi tiếp tục.", "warning"
    elif status == "UNKNOWN":
        title, content, tone = "Chưa thể kết luận", "Dữ liệu đã biết vẫn được giữ lại; phần chưa biết hiển thị là —.", "warning"
    else:
        title, content, tone = "Lưu ý và giả định", "Đọc các điều kiện này cùng với kết quả phía trên.", "warning"
    return AdvisorNoticeBlock(
        **_base(trace, "notice", title),
        tone=tone,
        content=content,
        items=items,
    )


def build_presentation_blocks(traces: list[dict[str, Any]]) -> list[AdvisorPresentationBlock]:
    """Convert the effective business traces into ordered, typed UI blocks."""
    business = [trace for trace in traces if trace.get("name") in CONVERTERS]
    buckets: dict[str, list[AdvisorPresentationBlock]] = {
        "metrics": [], "key_value": [], "table": [], "catalog": [], "source_table": [], "checklist": [], "timeline": [], "notice": [],
    }
    for trace in business:
        converter = CONVERTERS.get(trace.get("name"))
        if converter:
            converted = converter(trace)
            for block in converted:
                buckets[block.type].append(block)
        notice = _notice(trace)
        if notice is not None:
            buckets["notice"].append(notice)
    return [
        block
        for kind in ("metrics", "key_value", "table", "catalog", "source_table", "checklist", "timeline", "notice")
        for block in buckets[kind]
    ]
