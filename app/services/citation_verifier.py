"""Deterministic verification for extractive claims backed by RAG chunks."""
from __future__ import annotations

from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from app.services.knowledge_store import KnowledgeStore, safe_http_url


class RetrievalScores(BaseModel):
    """Scores explain retrieval order; they are never evidence by themselves."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    bm25: float | None = Field(default=None, allow_inf_nan=False)
    vector: float | None = Field(default=None, allow_inf_nan=False)
    rrf: float | None = Field(default=None, allow_inf_nan=False)
    reranker: float | None = Field(default=None, allow_inf_nan=False)


class AdvisorCitation(BaseModel):
    """A citation assembled by Python from one immutable chunk/version pair."""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    document_id: str
    document_version_id: int = Field(gt=0)
    document_title: str
    section: str | None = None
    page: int | None = None
    excerpt: str = Field(min_length=1)
    source_url: str
    form_url: str | None = None
    effective_from: str | None = None
    verification_status: Literal["VERIFIED", "NEEDS_REVIEW", "REVOKED"]
    retrieval_scores: RetrievalScores = Field(default_factory=RetrievalScores)


class CitationReport(BaseModel):
    status: Literal["VERIFIED", "UNKNOWN", "NEEDS_REVIEW"]
    issues: list[str] = []
    conflict_detected: bool = False


def verify_extractive_claims(store: KnowledgeStore, claims: list[str], citations: list[AdvisorCitation], *,
                              program: str | None = None, cohort: str | None = None,
                              effective_on: str | None = None) -> CitationReport:
    try:
        day = date.fromisoformat(effective_on).isoformat() if effective_on else date.today().isoformat()
    except ValueError:
        return CitationReport(status="UNKNOWN", issues=["Ngày hiệu lực không hợp lệ"])
    issues: list[str] = []
    conflict_detected = False
    if not claims or not citations:
        return CitationReport(status="UNKNOWN", issues=["Cần claim và citation đầy đủ"])
    with store.read_connection() as db:
        for claim in claims:
            if not any(claim.strip() and claim.strip() == citation.excerpt.strip() for citation in citations):
                issues.append("Claim không phải trích dẫn nguyên văn từ excerpt")
        for citation in citations:
            row = db.execute("""SELECT c.text,c.section,c.page_start,v.title,v.source_url,v.document_id,m.* FROM knowledge_chunks c
                JOIN knowledge_document_versions v ON v.id=c.version_id JOIN knowledge_metadata_revisions m ON m.id=(SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1)
                WHERE c.id=? AND c.version_id=?""", (citation.chunk_id, citation.document_version_id)).fetchone()
            if not row or citation.excerpt != row["text"] or citation.document_title != row["title"] or citation.source_url != row["source_url"] or citation.document_id != row["document_id"] or citation.page != row["page_start"] or citation.section != row["section"] or citation.effective_from != row["effective_from"] or citation.verification_status != row["verification_status"]:
                issues.append("Citation không khớp chunk/version/excerpt thật"); continue
            try: safe = safe_http_url(citation.form_url)
            except ValueError: safe = None
            if citation.form_url and (citation.form_url != row["form_url"] or not safe):
                issues.append("Form URL không lấy từ metadata đã lưu")
            if (row["verification_status"] != "VERIFIED" or not row["effective_from"]
                    or row["effective_from"] > day
                    or (row["effective_to"] and row["effective_to"] < day)
                    or (row["revoked_at"] and row["revoked_at"] <= day)
                    or row["superseded_by_version_id"]):
                issues.append("Citation không còn verified/hiệu lực")
            if not _scope_applies(row, program, cohort):
                issues.append("Citation không áp dụng chương trình/khóa")
            candidates = db.execute("""SELECT m.* FROM knowledge_document_versions v
                JOIN knowledge_metadata_revisions m ON m.id=(SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1)
                WHERE v.document_id=? AND m.verification_status='VERIFIED'
                  AND m.effective_from<=? AND (m.effective_to IS NULL OR m.effective_to>=?)
                  AND (m.revoked_at IS NULL OR m.revoked_at>?)
                  AND m.superseded_by_version_id IS NULL""", (row["document_id"], day, day, day)).fetchall()
            # Only versions applicable to this programme/cohort can make a
            # citation ambiguous. A future revocation keeps a past citation valid.
            if sum(1 for candidate in candidates if _scope_applies(candidate, program, cohort)) > 1:
                issues.append("Có nhiều version hiệu lực cùng phạm vi; cần rà soát")
                conflict_detected = True
            for counterpart_id in store.conflicting_version_ids(citation.document_version_id):
                counterpart = db.execute("""SELECT m.* FROM knowledge_metadata_revisions m
                    WHERE m.id=(SELECT id FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1)""",
                    (counterpart_id,)).fetchone()
                if (counterpart and counterpart["verification_status"] == "VERIFIED"
                        and counterpart["effective_from"] and counterpart["effective_from"] <= day
                        and (not counterpart["effective_to"] or counterpart["effective_to"] >= day)
                        and (not counterpart["revoked_at"] or counterpart["revoked_at"] > day)
                        and not counterpart["superseded_by_version_id"]
                        and _scope_applies(counterpart, program, cohort)):
                    issues.append("Có conflict đã được operator đăng ký với tài liệu khác; cần rà soát")
                    conflict_detected = True
                    break
    return CitationReport(status="NEEDS_REVIEW" if conflict_detected else "UNKNOWN" if issues else "VERIFIED",
                          issues=issues, conflict_detected=conflict_detected)


def _scope_applies(metadata, program: str | None, cohort: str | None) -> bool:
    scope = metadata["scope"]
    if scope == "GLOBAL":
        return True
    if scope == "PROGRAM":
        return bool(program) and metadata["program"] == program
    if scope == "PROGRAM_COHORT":
        return bool(program and cohort) and metadata["program"] == program and metadata["cohort"] == cohort
    return False
