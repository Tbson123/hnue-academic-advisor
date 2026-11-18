"""Conservative, extractive metadata candidates; never policy verification.

Offsets refer to immutable version Markdown. Ambiguous/repeated values remain
candidates, not values used by eligibility filters. No network or model needed.
"""
from __future__ import annotations

import json
import re

from app.services.knowledge_store import table_exists

EXTRACTOR_VERSION = "explicit-labels-v1"

# Require explicit labels. In particular, published_at and arbitrary years in a
# title are NOT issue dates, document years or effective dates.
PATTERNS = {
    "issuing_authority": r"(?:Đơn vị ban hành|Cơ quan ban hành)\s*:\s*([^\n|]+)",
    "document_number": r"(?:Số văn bản|Số hiệu)\s*:\s*([^\n|]+)",
    "document_type": r"(?:Loại văn bản|Loại tài liệu)\s*:\s*([^\n|]+)",
    "issued_on": r"Ngày ban hành\s*:\s*([^\n|]+)",
    "effective_from": r"(?:Ngày có hiệu lực|Có hiệu lực từ ngày)\s*:?\s*([^\n|]+)",
    "effective_to": r"(?:Ngày hết hiệu lực|Hết hiệu lực từ ngày)\s*:?\s*([^\n|]+)",
    "scope_text": r"(?:Phạm vi áp dụng|Đối tượng áp dụng)\s*:\s*([^\n|]+)",
    "program": r"Chương trình đào tạo\s*:\s*([^\n|]+)",
    "cohort": r"Khóa(?: tuyển sinh)?\s*:\s*([^\n|]+)",
}


def extract_candidates(markdown: str) -> dict:
    fields = {}
    for field, pattern in PATTERNS.items():
        matches = []
        for match in re.finditer(pattern, markdown, re.IGNORECASE):
            value = match.group(1).strip()
            if not value:
                continue
            matches.append({"value": value, "quote": match.group(0),
                            "start": match.start(), "end": match.end()})
        if matches:
            fields[field] = matches
    years = []
    for item in fields.get("issued_on", []):
        # Year only from an explicitly labelled issue date, still unreviewed.
        found = re.findall(r"\b(?:19|20|21)\d{2}\b", item["value"])
        if len(found) == 1:
            years.append({**item, "value": int(found[0])})
    if years:
        fields["document_year"] = years
    return {"extractor_version": EXTRACTOR_VERSION, "status": "NEEDS_REVIEW", "fields": fields}


def structural_metadata(text: str) -> dict:
    """Only structural labels anchored at line starts, not prose references."""
    result = {}
    for field, label in (("chapters", "Chương"), ("articles", "Điều"), ("items", "Mục")):
        matches = re.findall(rf"(?mi)^\s*(?:#{{1,6}}\s+)?({label}\s+(?:\d+|[IVXLCDM]+)\b[^\n]*)", text)
        result[field] = list(dict.fromkeys(matches))
    return result


def metadata_for_chunk(db, version_id: int, chunk_id: str) -> dict:
    """Read-compatible with old read-only archives; never migrate on requests."""
    row = db.execute("SELECT * FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1",
                     (version_id,)).fetchone()
    version = db.execute("""SELECT v.document_id,v.title,v.source_url,v.source_article_ids,v.published_at,v.content_checksum,
                         v.source_checksum,v.markdown_path,v.original_artifact_path,v.conversion_status,d.kind
                         FROM knowledge_document_versions v JOIN knowledge_documents d ON d.id=v.document_id WHERE v.id=?""",
                         (version_id,)).fetchone()
    chunk = db.execute("SELECT section,page_start,page_end,text,parent_chunk_id FROM knowledge_chunks WHERE id=? AND version_id=?",
                       (chunk_id, version_id)).fetchone()
    if not row or not version or not chunk:
        raise ValueError("Metadata không khớp chunk/version")
    keys = set(row.keys())
    names = ("document_type", "scope", "program", "cohort", "effective_from", "effective_to",
             "verification_status", "issuing_authority", "document_year", "document_number", "issued_on",
             "revoked_at", "superseded_by_version_id", "form_url")
    result = {name: row[name] if name in keys else None for name in names}
    result.update(dict(version))
    result["source_article_ids"] = json.loads(version["source_article_ids"])
    result.update({name: chunk[name] for name in ("section", "page_start", "page_end", "parent_chunk_id")})
    result.update(structural_metadata(chunk["text"]))
    result["metadata_revision_id"] = row["id"]
    result["review_evidence"] = json.loads(row["evidence_json"]) if "evidence_json" in keys else {}
    exists = table_exists(db, "knowledge_metadata_extractions")
    extraction = db.execute("SELECT payload_json FROM knowledge_metadata_extractions WHERE version_id=? ORDER BY id DESC LIMIT 1",
                            (version_id,)).fetchone() if exists else None
    result["extraction"] = json.loads(extraction[0]) if extraction else None
    result["chunking"] = None
    if table_exists(db, "knowledge_reviewed_chunks"):
        source = db.execute("SELECT source_json FROM knowledge_reviewed_chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if source:
            result["reviewed_source"] = json.loads(source[0])
    has_annotations = table_exists(db, "knowledge_chunk_metadata")
    annotation = db.execute("""SELECT a.*,g.chunker_version,g.config_json,g.active
        FROM knowledge_chunk_metadata a JOIN knowledge_semantic_generations g ON g.id=a.generation_id
        WHERE a.chunk_id=?""", (chunk_id,)).fetchone() if has_annotations else None
    if annotation:
        result["chunking"] = {
            "generation_id": annotation["generation_id"], "chunker_version": annotation["chunker_version"],
            "active": bool(annotation["active"]), "config": json.loads(annotation["config_json"]),
            "char_start": annotation["char_start"], "char_end": annotation["char_end"],
            "heading_path": json.loads(annotation["heading_path_json"]), "content_kind": annotation["content_kind"],
            "embedded_links": json.loads(annotation["links_json"]),
            "table_headers": json.loads(annotation["table_headers_json"]),
            "offset_basis": "version_markdown",
        }
    return result
