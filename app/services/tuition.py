"""Deterministic tuition estimates from locally audited, immutable VND rates.

The chat model never supplies a price.  Operators add a rate only through the
local CLI, which records an audit entry and binds the rate to one exact source
chunk/version in the RAG archive.  The runtime opens that archive read-only and
verifies the source again for every estimate.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal, Inexact, InvalidOperation, Rounded, localcontext
import sqlite3
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.services.citation_verifier import (
    AdvisorCitation,
    CitationReport,
    RetrievalScores,
    verify_extractive_claims,
)
from app.services.knowledge_store import KnowledgeStore, KnowledgeStoreUnavailable


TuitionStatus = Literal["VERIFIED", "UNKNOWN", "NEEDS_INPUT", "NEEDS_REVIEW"]
MAX_DECIMAL_SIGNIFICANT_DIGITS = 18
MAX_DECIMAL_ADJUSTED_EXPONENT = 18
MIN_DECIMAL_EXPONENT = -18


class TuitionEstimateInput(BaseModel):
    """Inputs which must be known by the caller; the rate is never an input."""

    model_config = ConfigDict(extra="forbid")

    program: str | None = Field(default=None, max_length=160)
    cohort: str | None = Field(default=None, max_length=80)
    credits: Decimal | None = None
    effective_on: str | None = None
    school_year: str | None = Field(default=None, pattern=r"^20\d{2}-20\d{2}$")


class TuitionEstimateOutput(BaseModel):
    """A typed result suitable for a tool response and presentation layer."""

    model_config = ConfigDict(extra="forbid")

    status: TuitionStatus
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    total: Decimal | None = None
    currency: Literal["VND"] = "VND"
    rate_id: str | None = None
    citation: AdvisorCitation | None = None
    citation_report: CitationReport | None = None
    missing_data: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    school_year: str | None = None
    rate_group: str | None = None


class TuitionRateRegistration(BaseModel):
    """CLI-only rate registration request.  Every field is deliberately exact."""

    model_config = ConfigDict(extra="forbid")

    program: str = Field(min_length=1, max_length=160)
    cohort: str = Field(min_length=1, max_length=80)
    effective_from: str
    effective_to: str | None = None
    unit_price: Decimal
    source_document_version_id: int = Field(gt=0)
    source_chunk_id: str = Field(min_length=1)
    actor: str = Field(min_length=1, max_length=160)
    note: str = Field(min_length=1, max_length=2000)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _required_text(value: str | None, label: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError(f"Cần {label}")
    return cleaned


def _iso_day(value: str | None, label: str) -> str:
    if not value:
        raise ValueError(f"Cần {label}")
    try:
        return date.fromisoformat(value).isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} phải có dạng YYYY-MM-DD") from exc


def _positive_decimal(value: object, label: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{label} phải là số Decimal dương hữu hạn")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label} phải là số Decimal dương hữu hạn") from exc
    if not result.is_finite() or result <= 0:
        raise ValueError(f"{label} phải là số Decimal dương hữu hạn")
    # Decimal accepts forms such as 1e100000 without allocating all zeroes.
    # Bound both precision and exponent before arithmetic can turn that into a
    # massive result or response payload.  The limits intentionally do not
    # round values; a currency rounding rule would need a reviewed policy.
    exponent = result.as_tuple().exponent
    if (len(result.as_tuple().digits) > MAX_DECIMAL_SIGNIFICANT_DIGITS
            or result.adjusted() > MAX_DECIMAL_ADJUSTED_EXPONENT
            or exponent < MIN_DECIMAL_EXPONENT):
        raise ValueError(
            f"{label} vượt giới hạn {MAX_DECIMAL_SIGNIFICANT_DIGITS} chữ số và độ lớn Decimal cho phép"
        )
    return result


def create_tuition_rate_schema(store: KnowledgeStore) -> None:
    """Create the registry from the local management CLI only.

    Estimation deliberately never calls this function: production mounts may
    expose the RAG archive read-only and a missing registry is simply UNKNOWN.
    """
    with store.connection() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS tuition_rates (
                id TEXT PRIMARY KEY,
                program TEXT NOT NULL,
                cohort TEXT NOT NULL,
                effective_from TEXT NOT NULL,
                effective_to TEXT,
                unit_price_vnd TEXT NOT NULL,
                currency TEXT NOT NULL CHECK(currency = 'VND'),
                source_document_version_id INTEGER NOT NULL
                    REFERENCES knowledge_document_versions(id),
                source_chunk_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                actor TEXT NOT NULL,
                note TEXT NOT NULL,
                CHECK(effective_to IS NULL OR effective_to >= effective_from)
            );
            CREATE INDEX IF NOT EXISTS ix_tuition_rates_scope_date
                ON tuition_rates(program, cohort, effective_from, effective_to);
            CREATE TABLE IF NOT EXISTS tuition_rate_audits (
                id INTEGER PRIMARY KEY,
                rate_id TEXT NOT NULL REFERENCES tuition_rates(id),
                action TEXT NOT NULL CHECK(action IN ('REGISTERED', 'REVOKED')),
                actor TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS tuition_rates_immutable_update
                BEFORE UPDATE ON tuition_rates
                BEGIN SELECT RAISE(ABORT, 'Tuition rates are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS tuition_rates_immutable_delete
                BEFORE DELETE ON tuition_rates
                BEGIN SELECT RAISE(ABORT, 'Tuition rates are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS tuition_rate_audits_immutable_update
                BEFORE UPDATE ON tuition_rate_audits
                BEGIN SELECT RAISE(ABORT, 'Tuition audits are immutable'); END;
            CREATE TRIGGER IF NOT EXISTS tuition_rate_audits_immutable_delete
                BEFORE DELETE ON tuition_rate_audits
                BEGIN SELECT RAISE(ABORT, 'Tuition audits are immutable'); END;
            """
        )


def source_citation(store: KnowledgeStore, *, document_version_id: int, chunk_id: str) -> AdvisorCitation:
    """Build a complete parent-section citation from a stored retrieval child.

    Registration keeps the child identity because it is the local evidence
    locator.  The public citation is its parent section, which prevents a child
    boundary from dropping a negation or qualifier when it is rendered in chat.
    """
    with store.read_connection() as db:
        row = db.execute(
            """SELECT c.id AS retrieval_chunk_id,c.level,c.parent_chunk_id,
                      p.id AS chunk_id,p.text,p.section,p.page_start,
                      v.id AS version_id,v.document_id,v.title,v.source_url,
                      m.effective_from,m.form_url,m.verification_status
                 FROM knowledge_chunks c
                 LEFT JOIN knowledge_chunks p ON p.id=c.parent_chunk_id
                 JOIN knowledge_document_versions v ON v.id=c.version_id
                 JOIN knowledge_metadata_revisions m ON m.id=(
                     SELECT id FROM knowledge_metadata_revisions
                     WHERE version_id=v.id ORDER BY id DESC LIMIT 1
                 )
                 WHERE c.id=? AND c.version_id=?""",
            (chunk_id, document_version_id),
        ).fetchone()
    if row is None or row["level"] != "CHILD" or not row["chunk_id"]:
        raise ValueError("Nguồn học phí phải là child chunk thật của document version")
    return AdvisorCitation(
        chunk_id=row["chunk_id"], document_id=row["document_id"],
        document_version_id=row["version_id"], document_title=row["title"],
        section=row["section"], page=row["page_start"], excerpt=row["text"],
        source_url=row["source_url"], form_url=row["form_url"],
        effective_from=row["effective_from"], verification_status=row["verification_status"],
        retrieval_scores=RetrievalScores(),
    )


def register_tuition_rate(store: KnowledgeStore, registration: TuitionRateRegistration) -> str:
    """Append a reviewed rate and audit record.  Intended exclusively for the CLI."""
    program = _required_text(registration.program, "chương trình")
    cohort = _required_text(registration.cohort, "khóa")
    effective_from = _iso_day(registration.effective_from, "effective_from")
    effective_to = _iso_day(registration.effective_to, "effective_to") if registration.effective_to else None
    if effective_to and effective_to < effective_from:
        raise ValueError("effective_to phải sau hoặc bằng effective_from")
    price = _positive_decimal(registration.unit_price, "unit_price")
    actor = _required_text(registration.actor, "actor audit")
    note = _required_text(registration.note, "note audit")

    # This verifies source identity, status, scope, date, revocation and active
    # operator-registered conflicts before an operator can bind a price to it.
    citation = source_citation(
        store, document_version_id=registration.source_document_version_id,
        chunk_id=registration.source_chunk_id,
    )
    report = verify_extractive_claims(
        store, [citation.excerpt], [citation], program=program, cohort=cohort,
        effective_on=effective_from,
    )
    if report.status != "VERIFIED":
        raise ValueError("Nguồn đơn giá chưa VERIFIED cho phạm vi/ngày hiệu lực: " + "; ".join(report.issues))

    create_tuition_rate_schema(store)
    rate_id = uuid4().hex
    with store.connection() as db:
        db.execute(
            """INSERT INTO tuition_rates
               (id,program,cohort,effective_from,effective_to,unit_price_vnd,currency,
                source_document_version_id,source_chunk_id,created_at,actor,note)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (rate_id, program, cohort, effective_from, effective_to, str(price), "VND",
             registration.source_document_version_id, registration.source_chunk_id,
             _now(), actor, note),
        )
        db.execute(
            "INSERT INTO tuition_rate_audits (rate_id,action,actor,note,created_at) VALUES (?, 'REGISTERED', ?, ?, ?)",
            (rate_id, actor, note, _now()),
        )
    return rate_id


def revoke_tuition_rate(store: KnowledgeStore, rate_id: str, *, actor: str, note: str) -> None:
    """Append a rate-level revocation without changing its audited facts/source."""
    rate_id = _required_text(rate_id, "rate_id")
    actor = _required_text(actor, "actor audit")
    note = _required_text(note, "note audit")
    # This is a CLI write operation. Runtime estimation reads the latest audit
    # projection and never calls it.
    create_tuition_rate_schema(store)
    with store.connection() as db:
        if not db.execute("SELECT 1 FROM tuition_rates WHERE id=?", (rate_id,)).fetchone():
            raise ValueError("Không tìm thấy rate_id để thu hồi")
        db.execute(
            "INSERT INTO tuition_rate_audits (rate_id,action,actor,note,created_at) VALUES (?, 'REVOKED', ?, ?, ?)",
            (rate_id, actor, note, _now()),
        )


def _exact_total(quantity: Decimal, unit_price: Decimal) -> Decimal:
    """Multiply bounded Decimals without silently using process-global precision."""
    precision = max(28, len(quantity.as_tuple().digits) + len(unit_price.as_tuple().digits) + 1)
    with localcontext() as context:
        context.prec = precision
        context.traps[Inexact] = True
        context.traps[Rounded] = True
        try:
            return quantity * unit_price
        except (Inexact, Rounded) as exc:  # defensive: inputs are bounded above
            raise ValueError("Tổng học phí cần rounding policy rõ ràng") from exc


def _result(status: TuitionStatus, *, missing_data: list[str] | None = None,
            issues: list[str] | None = None, citation: AdvisorCitation | None = None,
            citation_report: CitationReport | None = None, rate_id: str | None = None,
            quantity: Decimal | None = None, unit_price: Decimal | None = None) -> TuitionEstimateOutput:
    return TuitionEstimateOutput(
        status=status, quantity=quantity, unit_price=unit_price,
        total=_exact_total(quantity, unit_price) if quantity is not None and unit_price is not None else None,
        rate_id=rate_id, citation=citation, citation_report=citation_report,
        missing_data=missing_data or [], issues=issues or [],
    )


def estimate_tuition(store: KnowledgeStore, request: TuitionEstimateInput) -> TuitionEstimateOutput:
    """Estimate tuition: operator-registered rate when one exists, else the notice rate tables."""
    registry = _registry_present(store)
    if not registry:
        return _estimate_from_notices(store, request)
    return _estimate_from_registry(store, request)


def _registry_present(store: KnowledgeStore) -> bool:
    try:
        with store.read_connection() as db:
            from app.services.knowledge_store import table_exists
            return table_exists(db, "tuition_rates")
    except (FileNotFoundError, sqlite3.Error, KnowledgeStoreUnavailable):
        return False


def _estimate_from_notices(store: KnowledgeStore, request: TuitionEstimateInput) -> TuitionEstimateOutput:
    from app.services.tuition_notices import estimate_from_notices
    missing = [name for name, value in (("program", (request.program or "").strip()), ("credits", request.credits))
               if value in (None, "")]
    if missing:
        return _result("NEEDS_INPUT", missing_data=missing)
    try:
        quantity = _positive_decimal(request.credits, "credits")
    except ValueError as exc:
        return _result("NEEDS_INPUT", missing_data=[str(exc)])
    try:
        found = estimate_from_notices(store, program=request.program, cohort=request.cohort, credits=quantity,
                                      school_year=request.school_year, effective_on=request.effective_on)
    except (FileNotFoundError, sqlite3.Error, KnowledgeStoreUnavailable) as exc:
        return _result("UNKNOWN", issues=[f"Chưa đọc được kho văn bản học phí: {exc}"])
    if found["status"] not in ("VERIFIED", "NEEDS_REVIEW") or found.get("unit_price") is None:
        out = _result(found["status"], missing_data=found["missing_data"], issues=found["issues"])
        out.assumptions = found["assumptions"]
        return out
    out = _result(found["status"], quantity=quantity, unit_price=found["unit_price"],
                  rate_id=f"notice:{found['school_year']}:{found['group_label']}",
                  citation=found["citation"], citation_report=found["citation_report"], issues=found["issues"])
    out.assumptions, out.school_year, out.rate_group = found["assumptions"], found["school_year"], found["group_label"]
    return out


def _estimate_from_registry(store: KnowledgeStore, request: TuitionEstimateInput) -> TuitionEstimateOutput:
    """Read a uniquely applicable, currently verified registered rate and calculate with Decimal."""
    missing: list[str] = []
    program = (request.program or "").strip()
    cohort = (request.cohort or "").strip()
    if not program:
        missing.append("program")
    if not cohort:
        missing.append("cohort")
    if request.credits is None:
        missing.append("credits")
    if not request.effective_on:
        missing.append("effective_on")
    if missing:
        return _result("NEEDS_INPUT", missing_data=missing)
    try:
        quantity = _positive_decimal(request.credits, "credits")
        effective_on = _iso_day(request.effective_on, "effective_on")
    except ValueError as exc:
        return _result("NEEDS_INPUT", missing_data=[str(exc)])

    try:
        with store.read_connection() as db:
            rates = list(db.execute(
                """SELECT r.id AS id,r.unit_price_vnd,r.source_document_version_id,r.source_chunk_id
                   FROM tuition_rates r
                   JOIN tuition_rate_audits a ON a.id=(
                       SELECT id FROM tuition_rate_audits
                       WHERE rate_id=r.id ORDER BY id DESC LIMIT 1
                   )
                   WHERE r.program=? AND r.cohort=? AND r.effective_from<=?
                     AND (r.effective_to IS NULL OR r.effective_to>=?)
                     AND a.action='REGISTERED'
                   ORDER BY r.created_at,r.id""",
                (program, cohort, effective_on, effective_on),
            ))
    except (FileNotFoundError, sqlite3.OperationalError, KnowledgeStoreUnavailable) as exc:
        return _result("UNKNOWN", issues=[f"Chưa có registry đơn giá học phí đã kiểm toán: {exc}"])
    if not rates:
        return _result("UNKNOWN", issues=["Không có đơn giá VERIFIED phù hợp chương trình, khóa và ngày hiệu lực"])

    verified: list[tuple[sqlite3.Row, Decimal, AdvisorCitation, CitationReport]] = []
    review_issues: list[str] = []
    invalid_issues: list[str] = []
    for rate in rates:
        try:
            price = _positive_decimal(rate["unit_price_vnd"], "unit_price_vnd")
            citation = source_citation(
                store, document_version_id=int(rate["source_document_version_id"]),
                chunk_id=str(rate["source_chunk_id"]),
            )
            report = verify_extractive_claims(
                store, [citation.excerpt], [citation], program=program, cohort=cohort,
                effective_on=effective_on,
            )
        except (ValueError, sqlite3.Error, KnowledgeStoreUnavailable) as exc:
            invalid_issues.append(f"Rate {rate['id']} không còn có nguồn hợp lệ: {exc}")
            continue
        if report.status == "VERIFIED":
            verified.append((rate, price, citation, report))
        elif report.status == "NEEDS_REVIEW":
            review_issues.extend(report.issues or [f"Rate {rate['id']} có conflict nguồn"])
        else:
            invalid_issues.extend(report.issues or [f"Rate {rate['id']} không còn VERIFIED"])

    if review_issues:
        return _result("NEEDS_REVIEW", issues=sorted(set(review_issues)))
    if len(verified) != 1:
        if len(verified) > 1:
            return _result(
                "NEEDS_REVIEW",
                issues=["Có nhiều đơn giá VERIFIED chồng lấp cho cùng chương trình, khóa và ngày hiệu lực"],
            )
        return _result(
            "UNKNOWN",
            issues=invalid_issues or ["Không có đơn giá VERIFIED phù hợp chương trình, khóa và ngày hiệu lực"],
        )
    rate, price, citation, report = verified[0]
    return _result(
        "VERIFIED", quantity=quantity, unit_price=price, rate_id=str(rate["id"]),
        citation=citation, citation_report=report,
    )
