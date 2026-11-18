from datetime import date
from decimal import Decimal

import pytest

from app.services import tuition_notices
from app.services.knowledge_store import KnowledgeStore
from app.services.tuition import TuitionEstimateInput, estimate_tuition
from tests.test_tuition import _legacy

TABLE = ("## Trang 1\n\nĐịnh mức học phí (theo tín chỉ)\n1.1 | Đào tạo giáo viên 410.000đ\n"
         "3.1 | Công nghệ thông tin 540.000đ\n4 | Khối ngành VII: Nhân văn 460.000đ")


def notice_store(tmp_path, *, reviewed=False, text=TABLE):
    legacy = tmp_path / "legacy.sqlite3"
    _legacy(legacy, [("notice-570", "Thông báo thu học phí HK1/2025-2026", text)])
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)
    with store.read_connection() as db:
        version = db.execute("SELECT id FROM knowledge_document_versions").fetchone()[0]
    if reviewed:
        store.review_metadata(version, verification_status="VERIFIED", document_type="TUITION", scope="GLOBAL",
                              program=None, cohort=None, effective_from="2025-08-01", note="Đối chiếu", actor="reviewer")
    store.rebuild_chunks(version, child_chars=400, overlap=20)
    return store, version


@pytest.fixture
def rates(monkeypatch):
    def install(version):
        data = {
            "years": {"2025-2026": {"valid_from": "2025-08-01", "scope_note": "TB 570", "sources": [version],
                                    "rates": {"TEACHER": 410000, "IT": 540000, "SOCIAL_HUMANITIES": 460000}},
                      "2024-2025": {"valid_from": "2024-08-01", "scope_note": "TB 506", "sources": [version],
                                    "rates": {"MATH_IT": 999000}}},
            "group_fallback": {"IT": "MATH_IT"},
            "group_labels": {"TEACHER": "GV", "IT": "CNTT", "SOCIAL_HUMANITIES": "VII", "MATH_IT": "V"},
            "programs": tuition_notices.load_rates()["programs"],
        }
        monkeypatch.setattr(tuition_notices, "load_rates", lambda: data)
    return install


def estimate(store, **values):
    payload = {"program": "cử nhân CNTT", "cohort": "k73", "credits": Decimal("18")}
    payload.update(values)
    return estimate_tuition(store, TuitionEstimateInput(**payload))


@pytest.mark.parametrize("program,group", [
    ("sp toán", "TEACHER"), ("Sư phạm Tin", "TEACHER"), ("giáo dục mầm non", "TEACHER"),
    ("cử nhân CNTT", "IT"), ("Công nghệ thông tin", "IT"), ("hoá học", "CHEMISTRY"), ("vật lý học", "BIO_PHYSICS"),
    ("cử nhân toán", "MATH"), ("ngôn ngữ anh", "SOCIAL_HUMANITIES"), ("tâm lý học giáo dục", "SOCIAL_HUMANITIES"),
    ("quản lý giáo dục", "EDU_MANAGEMENT"), ("kinh tế", None), ("", None),
])
def test_program_names_map_to_rate_groups(program, group):
    assert tuition_notices.program_group(program) == group


def test_school_year_boundary_is_august():
    assert tuition_notices.school_year_of(date(2026, 7, 31)) == "2025-2026"
    assert tuition_notices.school_year_of(date(2026, 8, 1)) == "2026-2027"
    assert tuition_notices.parse_school_year("kỳ 1 năm học 2024 - 2025") == "2024-2025"
    assert tuition_notices.parse_school_year("2024-2026") is None


def test_unreviewed_notice_gives_labelled_estimate(tmp_path, rates):
    store, version = notice_store(tmp_path)
    rates(version)
    result = estimate(store, school_year="2025-2026")
    assert result.status == "NEEDS_REVIEW"
    assert result.unit_price == Decimal(540000) and result.total == Decimal(9720000)
    assert result.citation and "540.000" in result.citation.excerpt
    assert any("chưa được duyệt" in issue for issue in result.issues)


def test_reviewed_notice_is_verified(tmp_path, rates):
    store, version = notice_store(tmp_path, reviewed=True)
    rates(version)
    result = estimate(store, school_year="2025-2026", effective_on="2025-10-01")
    assert result.status == "VERIFIED" and result.total == Decimal(9720000)


def test_price_missing_from_source_fails_closed(tmp_path, rates):
    store, version = notice_store(tmp_path, text=TABLE.replace("540.000", "5?0.000"))
    rates(version)
    result = estimate(store, school_year="2025-2026")
    assert result.status == "UNKNOWN" and result.total is None


def test_school_year_without_table(tmp_path, rates):
    store, version = notice_store(tmp_path)
    rates(version)
    assert estimate(store, school_year="2022-2023").status == "UNKNOWN"
    implicit = estimate(store, effective_on="2026-11-08")
    assert implicit.status == "NEEDS_REVIEW" and implicit.school_year == "2025-2026"
    assert any("2026-2027" in note for note in implicit.assumptions)


def test_older_year_uses_its_own_group_fallback(tmp_path, rates):
    store, version = notice_store(tmp_path)
    rates(version)
    # 999000 is not printed in the source, so the older table cannot be used.
    assert estimate(store, school_year="2024-2025").status == "UNKNOWN"


def test_unknown_program_and_missing_credits_need_input(tmp_path, rates):
    store, version = notice_store(tmp_path)
    rates(version)
    assert estimate(store, program="kinh tế").status == "NEEDS_INPUT"
    assert estimate(store, credits=None).status == "NEEDS_INPUT"


def test_teacher_policy_notes_follow_cohort(tmp_path, rates):
    store, version = notice_store(tmp_path)
    rates(version)
    old = estimate(store, program="sp toán", cohort="k70", school_year="2025-2026")
    new = estimate(store, program="sp toán", cohort="k73", school_year="2025-2026")
    assert old.unit_price == Decimal(410000)
    assert any("K70 trở về trước" in note for note in old.assumptions)
    assert any("Nghị định 116" in note for note in new.assumptions)


def test_presentation_labels_unreviewed_estimate(tmp_path, rates, monkeypatch):
    from types import SimpleNamespace
    from app.agents import academic_tools
    from app.agents.presentation import _tuition
    store, version = notice_store(tmp_path)
    rates(version)
    monkeypatch.setattr(academic_tools, "knowledge_store_from_settings", lambda _settings: store)
    output = academic_tools.calculate_tuition(SimpleNamespace(), academic_tools.TuitionEstimateToolInput(
        program="cử nhân CNTT", credits=18, school_year="2025-2026"))
    assert output["status"] == "NEEDS_REVIEW" and output["data"]["total"] in ("9720000", 9720000)
    blocks = _tuition({"tool": "calculate_tuition", "call_id": "c1", "output": output})
    assert blocks and "chưa duyệt" in blocks[0].title
