"""Tuition estimates from the per-credit rate tables printed in HNUE tuition notices.

`app/data/tuition_rates.json` copies each school year's "Định mức học phí (theo tín chỉ)"
table from notices that are in the RAG archive.  A rate is used only when its exact
figure is found again in a chunk of one of the listed source versions, so the JSON file
cannot silently drift from the evidence; that chunk becomes the citation.  The model
never supplies a price and Python does all arithmetic.
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from app.services.citation_verifier import verify_extractive_claims

RATES_PATH = Path(__file__).resolve().parents[1] / "data" / "tuition_rates.json"
SCHOOL_YEAR_RE = re.compile(r"(20\d{2})\s*[-–/]\s*(20\d{2})")
COHORT_RE = re.compile(r"(\d{2,3})")
TZ = ZoneInfo("Asia/Ho_Chi_Minh")


@lru_cache(maxsize=1)
def load_rates() -> dict:
    return json.loads(RATES_PATH.read_text(encoding="utf-8"))


def fold(text: str | None) -> str:
    """Lowercase, strip Vietnamese diacritics and punctuation for name matching."""
    text = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


def program_group(program: str | None) -> str | None:
    """Map a program name as the student wrote it to a rate group, or None if unknown."""
    text = fold(program)
    if not text:
        return None
    padded = f" {text} "
    first = text.split()[0]
    for entry in load_rates()["programs"]:
        if any(f" {m} " in padded for m in entry["match"]) or first in entry.get("token_prefix", []):
            return entry["group"]
    return None


def school_year_of(day: date) -> str:
    """HNUE school year containing a day; a year starts in August (HK1 notices follow)."""
    start = day.year if day.month >= 8 else day.year - 1
    return f"{start}-{start + 1}"


def parse_school_year(text: str | None) -> str | None:
    match = SCHOOL_YEAR_RE.search(text or "")
    if not match or int(match.group(2)) != int(match.group(1)) + 1:
        return None
    return f"{match.group(1)}-{match.group(2)}"


def cohort_number(cohort: str | None) -> int | None:
    match = COHORT_RE.search(cohort or "")
    return int(match.group(1)) if match else None


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _find_source_chunk(store, version_ids: list[int], price: int) -> tuple[str, int] | None:
    """First CHILD chunk (of the listed versions) whose own text shows the price."""
    needle = str(price)
    with store.read_connection() as db:
        for version_id in version_ids:
            rows = db.execute(
                "SELECT id,text FROM knowledge_chunks WHERE version_id=? AND level='CHILD' ORDER BY ordinal",
                (version_id,),
            ).fetchall()
            for row in rows:
                if needle in _digits(row["text"]):
                    return str(row["id"]), version_id
    return None


def estimate_from_notices(store, *, program: str | None, cohort: str | None, credits: Decimal,
                          school_year: str | None = None, effective_on: str | None = None) -> dict:
    """Return a dict with status VERIFIED/UNKNOWN/NEEDS_INPUT/NEEDS_REVIEW and, when verified, price data.

    Keys: status, unit_price, school_year, group_label, citation, citation_report,
    assumptions (list[str]), missing_data (list[str]), issues (list[str]).
    """
    from app.services.tuition import source_citation  # local import: tuition imports this module

    data = load_rates()
    out = {"status": "UNKNOWN", "assumptions": [], "missing_data": [], "issues": []}
    group = program_group(program)
    if group is None:
        out["status"] = "NEEDS_INPUT"
        out["missing_data"].append("Chưa xác định được khối ngành của chương trình đã nêu; cần tên ngành cụ thể")
        return out

    years = data["years"]
    requested = school_year
    if requested is None:
        try:
            day = date.fromisoformat(effective_on) if effective_on else datetime.now(TZ).date()
        except ValueError:
            out["status"] = "NEEDS_INPUT"
            out["missing_data"].append("effective_on phải có dạng YYYY-MM-DD")
            return out
        requested = school_year_of(day)
        if requested not in years:
            latest = max(years)
            out["assumptions"].append(
                f"Kho chưa có thông báo đơn giá học phí năm học {requested}; dùng mức năm học {latest} mới nhất trong kho.")
            requested = latest
    elif requested not in years:
        out["issues"].append(f"Kho chưa có bảng đơn giá học phí năm học {requested}.")
        return out

    year = years[requested]
    rates = year["rates"]
    rate_group = group if group in rates else data["group_fallback"].get(group)
    if rate_group not in rates:
        out["issues"].append(f"Bảng đơn giá năm học {requested} không có nhóm ngành phù hợp.")
        return out
    price = int(rates[rate_group])
    found = _find_source_chunk(store, list(year["sources"]), price)
    if found is None:
        out["issues"].append("Không tìm lại được đơn giá trong văn bản nguồn của kho; không ước tính.")
        return out
    chunk_id, version_id = found
    try:
        citation = source_citation(store, document_version_id=version_id, chunk_id=chunk_id)
    except ValueError as exc:
        out["issues"].append(f"Nguồn đơn giá không hợp lệ: {exc}")
        return out

    report = verify_extractive_claims(store, [citation.excerpt], [citation])
    status = "VERIFIED"
    if report.status != "VERIFIED":
        # The archive is still awaiting metadata review: keep the figure, label it unreviewed
        # (same policy as document search). Any other verifier failure is fail-closed.
        if citation.verification_status != "NEEDS_REVIEW" or report.conflict_detected:
            out["status"] = "NEEDS_REVIEW" if report.conflict_detected else "UNKNOWN"
            out["issues"].extend(report.issues or ["Nguồn đơn giá chưa VERIFIED"])
            return out
        status = "NEEDS_REVIEW"
        out["issues"].append("Thông báo nguồn trong kho chưa được duyệt metadata; số liệu chép từ văn bản, cần đối chiếu.")
    out["assumptions"].append(f"Đơn giá năm học {requested} ({year['scope_note']}).")
    if group == "TEACHER":
        number = cohort_number(cohort)
        if number is not None and number <= 70:
            out["assumptions"].append(
                "Sinh viên sư phạm từ K70 trở về trước được miễn học phí; mức này chỉ áp dụng cho học lại, học cải thiện và Chương trình 2.")
        else:
            out["assumptions"].append(
                "Sinh viên sư phạm từ K71 đã được duyệt hưởng Nghị định 116: Nhà nước hỗ trợ tiền đóng học phí theo mức này, "
                "sinh viên chỉ tự đóng học lại, học cải thiện và Chương trình 2; không đăng ký hưởng thì đóng theo số tín chỉ.")
    out.update(
        status=status, unit_price=Decimal(price), school_year=requested,
        group_label=data["group_labels"][rate_group], citation=citation, citation_report=report,
    )
    return out
