"""Read-only inventory, independent of retrieval scores and policy eligibility.

Count a standalone form once, and an identified embedded form once per source.
Pages, child chunks and repeated parent contexts are never inventory items.
The category map describes the publisher's sections, not question routing.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from app.services.knowledge_sources import canonical_source_url
from app.services.knowledge_store import (
    KnowledgeStoreUnavailable, json_text_sql, table_exists,
)

CatalogGroup = Literal["FORMS", "DOCUMENTS", "FINANCE", "REGULATIONS", "OTHER"]
GROUP_LABELS = {
    "FORMS": "Biểu mẫu",
    "DOCUMENTS": "Văn bản – Hướng dẫn",
    "FINANCE": "Học phí – Học bổng",
    "REGULATIONS": "Quy chế – Quy định",
    "OTHER": "Thông báo – Khác",
}
SOURCE_CATEGORIES = json.loads(
    (Path(__file__).resolve().parents[1] / "data/knowledge_catalog_categories.json").read_text()
)


class CatalogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: Literal["ALL", "FORMS", "DOCUMENTS", "FINANCE", "REGULATIONS", "OTHER"] | None = Field(
        default=None, description="None: group counts only. ALL: list across groups. A named group: list that group.")
    query: str = Field(default="", max_length=160,
        description="Optional title filter only, not the full conversational question. Empty lists every title in the group.")
    page: int = Field(default=1, ge=1, le=100000)
    page_size: int = Field(default=10, ge=1, le=20)


class CatalogGroupCount(BaseModel):
    key: CatalogGroup
    label: str
    count: int = Field(ge=0)


class CatalogItem(BaseModel):
    item_id: str
    title: str
    kind: Literal["FORM", "DOCUMENT"]
    group: CatalogGroup
    source_url: str


class CatalogPage(BaseModel):
    groups: list[CatalogGroupCount]
    group: str | None
    query: str
    total_entries: int
    total: int
    page: int
    page_size: int
    pages: int
    items: list[CatalogItem]


class CatalogImage(BaseModel):
    url: str = Field(pattern=r"^/api/knowledge/assets/[a-f0-9]{64}\.png$")
    pdf_page: int = Field(gt=0)
    role: Literal["TABLE_AND_CAPTION", "LINKED_CONTEXT", "LINKED_NOTES"]


class CatalogDetail(CatalogItem):
    images: list[CatalogImage] = Field(default_factory=list)


def _fold(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", value.casefold())
                   if unicodedata.category(c) != "Mn").replace("đ", "d")


def _source_category(url: str) -> str | None:
    parsed = urlsplit(url)
    section = parsed.path.strip("/").split("/")[0]
    return SOURCE_CATEGORIES.get(f"{parsed.scheme}://{parsed.netloc}/{section}")


def _entries(store) -> list[dict]:
    with store.read_connection() as db:
        rows = [dict(r) for r in db.execute("""SELECT v.id,v.document_id,v.title,v.source_url,
            v.source_article_ids,v.source_checksum,m.document_type,d.kind FROM knowledge_document_versions v
            JOIN knowledge_documents d ON d.id=v.document_id
            JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id)
                FROM knowledge_metadata_revisions WHERE version_id=v.id)
            WHERE d.kind IN ('ARTICLE','ATTACHMENT') AND v.conversion_status='EXTRACTED'
                AND v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)
                AND m.verification_status IN ('VERIFIED','NEEDS_REVIEW')
                AND m.revoked_at IS NULL AND m.superseded_by_version_id IS NULL
                AND EXISTS (SELECT 1 FROM knowledge_chunks c WHERE c.version_id=v.id
                    AND c.level='PARENT' AND """ + store.active_chunk_sql(db, "c") + ") ORDER BY v.id")]
        previews = {}
        if table_exists(db, "knowledge_reviewed_chunks"):
            preview_sql = json_text_sql(db, "r.source_json", "$.table_preview")
            kind_sql = json_text_sql(db, "r.source_json", "$.table_preview.preview_kind")
            for row in db.execute("SELECT c.version_id," + preview_sql + " preview FROM knowledge_chunks c "
                    "JOIN knowledge_reviewed_chunks r ON r.chunk_id=c.id WHERE c.level='PARENT' AND "
                    + store.active_chunk_sql(db, "c") + " AND " + kind_sql
                    + " IN ('FORM','FORM_WITH_INSTRUCTIONS') ORDER BY c.version_id,c.ordinal"):
                preview = json.loads(row["preview"])
                if preview.get("table_id") and preview.get("title"):
                    saved = previews.setdefault(row["version_id"], {}).setdefault(preview["table_id"],
                        {**preview, "images": []})
                    for image in preview.get("images", []):
                        if image not in saved["images"]:
                            saved["images"].append(image)

    article_groups = {}
    for row in rows:
        if row["kind"] == "ARTICLE" and (category := _source_category(row["source_url"])):
            for aid in json.loads(row["source_article_ids"]):
                article_groups.setdefault(str(aid), set()).add(category)
    entries = {}
    for row in rows:
        url = canonical_source_url(row["source_url"])
        groups = {category for aid in json.loads(row["source_article_ids"])
                  for category in article_groups.get(str(aid), set())}
        category = _source_category(url) or (next(iter(groups)) if len(groups) == 1 else "OTHER")
        forms = previews.get(row["id"], {})
        if row["document_type"] != "FORM":
            identity = "DOCUMENT:" + (row["source_checksum"] or url)
            entries[identity] = dict(title=row["title"], kind="DOCUMENT", group=category,
                                     source_url=url, images=[])
        elif not forms:
            forms = {"standalone": {"title": row["title"], "images": []}}
        for form_id, preview in forms.items():
            identity = f"FORM:{url}:{form_id}"
            entries[identity] = dict(title=preview["title"].strip(), kind="FORM", group="FORMS",
                                     source_url=url, images=preview.get("images", []))
    return [dict(item_id=hashlib.sha256(identity.encode()).hexdigest(), **entry)
            for identity, entry in sorted(entries.items(), key=lambda item: (_fold(item[1]["title"]), item[0]))]


def list_catalog(store, request: CatalogRequest) -> CatalogPage:
    entries = _entries(store)
    terms = _fold(request.query).split()
    matches = [item for item in entries if all(term in _fold(item["title"]) for term in terms)]
    groups = [CatalogGroupCount(key=key, label=label,
                count=sum(item["group"] == key for item in matches)) for key, label in GROUP_LABELS.items()]
    selected = [item for item in matches if request.group in (None, "ALL", item["group"])]
    pages = max(1, (len(selected) + request.page_size - 1) // request.page_size)
    page = min(request.page, pages)
    start = (page - 1) * request.page_size
    items = selected[start:start + request.page_size] if request.group or terms else []
    return CatalogPage(groups=groups, group=request.group, query=request.query,
        total_entries=len(entries), total=len(selected), page=page, page_size=request.page_size,
        pages=pages, items=[CatalogItem(**item) for item in items])


def catalog_detail(store, item_id: str) -> CatalogDetail | None:
    return next((CatalogDetail(**item) for item in _entries(store) if item["item_id"] == item_id), None)


CATALOG_ERRORS = (FileNotFoundError, sqlite3.OperationalError, KnowledgeStoreUnavailable)
