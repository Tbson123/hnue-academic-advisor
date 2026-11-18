from decimal import Decimal
import sqlite3

import pytest

from app.services.knowledge_store import KnowledgeStore
from app.services.tuition import (
    TuitionEstimateInput,
    TuitionRateRegistration,
    create_tuition_rate_schema,
    estimate_tuition,
    register_tuition_rate,
    revoke_tuition_rate,
)


def _legacy(path, rows):
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE documents (
        id TEXT PRIMARY KEY,kind TEXT,title TEXT,category TEXT,source_url TEXT,
        article_ids TEXT,published_at TEXT,effective_from TEXT,verification_status TEXT,
        conversion_status TEXT,markdown TEXT,markdown_path TEXT,original_path TEXT,
        checksum TEXT,warnings TEXT,imported_at TEXT)""")
    for identifier, title, text in rows:
        db.execute("INSERT INTO documents VALUES (?, 'ATTACHMENT', ?, '', ?, '[]', NULL, NULL, 'NEEDS_REVIEW', 'EXTRACTED', ?, NULL, NULL, ?, '', '')", (
            identifier, title, f"https://hnue.edu.vn/{identifier}.pdf", text, identifier,
        ))
    db.commit()
    db.close()


def reviewed_store(tmp_path, *, second_source=False):
    legacy = tmp_path / "legacy.sqlite3"
    rows = [("tuition-a", "Học phí K70", "## Trang 1\n\nĐơn giá học phí CNTT K70 là 650000 VND mỗi tín chỉ.")]
    if second_source:
        rows.append(("tuition-b", "Học phí thay thế", "## Trang 2\n\nĐơn giá học phí CNTT K70 là 700000 VND mỗi tín chỉ."))
    _legacy(legacy, rows)
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)
    with store.read_connection() as db:
        versions = {row["title"]: row["id"] for row in db.execute("SELECT id,title FROM knowledge_document_versions")}
    for version in versions.values():
        store.review_metadata(
            version, verification_status="VERIFIED", document_type="TUITION",
            scope="PROGRAM_COHORT", program="CNTT", cohort="K70",
            effective_from="2026-01-01", note="Đối chiếu quyết định gốc", actor="reviewer",
        )
        store.rebuild_chunks(version, child_chars=200, overlap=20)
    return store, versions


def source_chunk(store, version_id):
    with store.read_connection() as db:
        return db.execute(
            "SELECT id FROM knowledge_chunks WHERE version_id=? AND level='CHILD' ORDER BY ordinal LIMIT 1",
            (version_id,),
        ).fetchone()[0]


def registration(version_id, chunk_id, *, price="650000", **overrides):
    values = {
        "program": "CNTT", "cohort": "K70", "effective_from": "2026-01-01",
        "effective_to": None, "unit_price": Decimal(price),
        "source_document_version_id": version_id, "source_chunk_id": chunk_id,
        "actor": "reviewer", "note": "Đăng ký sau khi kiểm toán quyết định học phí",
    }
    values.update(overrides)
    return TuitionRateRegistration(**values)


def estimate(store, **values):
    payload = {"program": "CNTT", "cohort": "K70", "credits": Decimal("3.5"), "effective_on": "2026-09-01"}
    payload.update(values)
    return estimate_tuition(store, TuitionEstimateInput(**payload))


def test_fractional_credits_are_calculated_with_decimal_and_audited_source(tmp_path):
    store, versions = reviewed_store(tmp_path)
    chunk_id = source_chunk(store, versions["Học phí K70"])
    rate_id = register_tuition_rate(store, registration(versions["Học phí K70"], chunk_id))

    result = estimate(store)

    assert result.status == "VERIFIED"
    assert result.quantity == Decimal("3.5")
    assert result.unit_price == Decimal("650000")
    assert result.total == Decimal("2275000.0")
    assert result.currency == "VND" and result.rate_id == rate_id
    assert result.citation and result.citation.document_version_id == versions["Học phí K70"]
    assert result.citation and result.citation.excerpt.startswith("## Trang 1")
    with store.read_connection() as db:
        audit = db.execute("SELECT action,actor,note FROM tuition_rate_audits WHERE rate_id=?", (rate_id,)).fetchone()
    assert tuple(audit) == ("REGISTERED", "reviewer", "Đăng ký sau khi kiểm toán quyết định học phí")


def test_long_valid_decimal_product_is_exact_without_global_precision_rounding(tmp_path):
    store, versions = reviewed_store(tmp_path)
    version = versions["Học phí K70"]
    price = Decimal("123456789012345678")
    register_tuition_rate(store, registration(version, source_chunk(store, version), price=str(price)))

    quantity = Decimal("9.87654321098765432")
    result = estimate(store, credits=quantity)

    assert result.status == "VERIFIED"
    assert result.total == Decimal("1219326311370217943.22511812221002896")


@pytest.mark.parametrize("bad", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity"), Decimal("1e100000")])
def test_invalid_credit_decimals_need_input_without_calculation(tmp_path, bad):
    store, _ = reviewed_store(tmp_path)
    # model_construct covers values an untrusted adapter may already have parsed.
    request = TuitionEstimateInput.model_construct(
        program="CNTT", cohort="K70", credits=bad, effective_on="2026-09-01",
    )
    result = estimate_tuition(store, request)
    assert result.status == "NEEDS_INPUT"
    assert result.total is None


@pytest.mark.parametrize("bad", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity"), Decimal("1e100000")])
def test_invalid_rate_decimals_cannot_be_registered(tmp_path, bad):
    store, versions = reviewed_store(tmp_path)
    chunk_id = source_chunk(store, versions["Học phí K70"])
    item = registration(versions["Học phí K70"], chunk_id)
    item.unit_price = bad
    with pytest.raises(ValueError, match="Decimal|unit_price"):
        register_tuition_rate(store, item)


def test_exact_scope_and_date_are_required_and_no_runtime_schema_write(tmp_path):
    store, versions = reviewed_store(tmp_path)
    # The source archive exists but no CLI initialized the rate schema. Runtime
    # responds UNKNOWN; it must not create any table on a read path.
    result = estimate(store)
    assert result.status == "UNKNOWN"
    with store.read_connection() as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='tuition_rates'").fetchone() is None

    chunk_id = source_chunk(store, versions["Học phí K70"])
    register_tuition_rate(store, registration(versions["Học phí K70"], chunk_id))
    assert estimate(store, program=None).status == "NEEDS_INPUT"
    assert estimate(store, cohort=None).status == "NEEDS_INPUT"
    assert estimate(store, effective_on=None).status == "NEEDS_INPUT"
    assert estimate(store, effective_on="2025-12-31").status == "UNKNOWN"


@pytest.mark.parametrize("review", [
    {"scope": "PROGRAM_COHORT", "program": "KHSP", "cohort": "K70"},
    {"effective_from": "2027-01-01"},
    {"effective_to": "2026-06-01"},
    {"verification_status": "REVOKED", "revoked_at": "2026-06-01"},
])
def test_runtime_rechecks_scope_date_expiry_and_revocation(tmp_path, review):
    store, versions = reviewed_store(tmp_path)
    version = versions["Học phí K70"]
    register_tuition_rate(store, registration(version, source_chunk(store, version)))
    metadata = {
        "verification_status": "VERIFIED", "document_type": "TUITION",
        "scope": "PROGRAM_COHORT", "program": "CNTT", "cohort": "K70",
        "effective_from": "2026-01-01", "effective_to": None, "revoked_at": None,
    }
    metadata.update(review)
    store.review_metadata(version, note="Thay đổi metadata để kiểm tra runtime", actor="reviewer", **metadata)
    assert estimate(store).status == "UNKNOWN"


def test_conflicting_source_or_overlapping_verified_rates_need_review(tmp_path):
    store, versions = reviewed_store(tmp_path, second_source=True)
    first = versions["Học phí K70"]
    second = versions["Học phí thay thế"]
    first_chunk = source_chunk(store, first)
    valid_rate = register_tuition_rate(store, registration(first, first_chunk))
    wrong_rate = register_tuition_rate(store, registration(first, first_chunk, price="700000"))
    assert estimate(store).status == "NEEDS_REVIEW"
    revoke_tuition_rate(store, wrong_rate, actor="reviewer", note="Rate nhập nhầm cần thu hồi")
    resolved = estimate(store)
    assert resolved.status == "VERIFIED" and resolved.rate_id == valid_rate and resolved.unit_price == Decimal("650000")
    with store.read_connection() as db:
        audit = db.execute("SELECT action,actor,note FROM tuition_rate_audits WHERE rate_id=? ORDER BY id", (wrong_rate,)).fetchall()
    assert [tuple(row) for row in audit] == [
        ("REGISTERED", "reviewer", "Đăng ký sau khi kiểm toán quyết định học phí"),
        ("REVOKED", "reviewer", "Rate nhập nhầm cần thu hồi"),
    ]

    # In a fresh registry, a conflict on the source itself is also surfaced at
    # calculation time rather than trusting the old registration.
    other = tmp_path / "conflict"
    other.mkdir()
    conflicting_store, conflict_versions = reviewed_store(other, second_source=True)
    first = conflict_versions["Học phí K70"]
    second = conflict_versions["Học phí thay thế"]
    register_tuition_rate(conflicting_store, registration(first, source_chunk(conflicting_store, first)))
    conflicting_store.register_conflict(first, second, note="Hai quyết định cùng kỳ mâu thuẫn", actor="reviewer")
    assert estimate(conflicting_store).status == "NEEDS_REVIEW"


def test_registered_rows_cannot_be_updated_or_deleted(tmp_path):
    store, versions = reviewed_store(tmp_path)
    rate_id = register_tuition_rate(store, registration(versions["Học phí K70"], source_chunk(store, versions["Học phí K70"])))
    with store.connection() as db:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("UPDATE tuition_rates SET unit_price_vnd='1' WHERE id=?", (rate_id,))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            db.execute("DELETE FROM tuition_rates WHERE id=?", (rate_id,))
