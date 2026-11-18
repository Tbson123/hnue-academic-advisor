"""Read-only document, tuition, catalog and schedule tools for the chat model."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from functools import lru_cache
import sqlite3
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.api import ensure_finite_numbers
from app.core.config import get_settings
from app.services.knowledge_store import KnowledgeStore, KnowledgeStoreUnavailable, knowledge_store_from_settings
from app.services.knowledge_retrieval import HybridRetriever, LocalCrossEncoder, LocalSentenceTransformer
from app.services.citation_verifier import AdvisorCitation, CitationReport, RetrievalScores, verify_extractive_claims
from app.services.tuition import TuitionEstimateInput, estimate_tuition
from app.services.knowledge_sources import canonical_source_url
from app.services.knowledge_inference import RemoteKnowledgeModels
from app.services.knowledge_navigation import SearchIntent


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def finite_numbers(cls, value):
        return ensure_finite_numbers(value)


class ToolInput(StrictModel):
    pass


ToolStatus = Literal[
    "OK", "NEEDS_INPUT", "UNKNOWN", "NEEDS_REVIEW", "INFEASIBLE", "UNSUPPORTED",
    "NOT_FOUND", "INVALID_ARGUMENTS", "ERROR",
]
class ToolOutput(StrictModel):
    status: ToolStatus
    data: Any = None
    missing_data: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: list[str] = Field(default_factory=list)


class EmptyInput(ToolInput):
    pass


class OfficialDocumentSearchInput(ToolInput):
    query: str = Field(min_length=2, max_length=500)
    search_intent: SearchIntent = Field(default='CONTENT',
        description='CONTENT explains facts/procedures, including questions about forms; FORM obtains a blank form; LINK finds a destination; PREVIEW requests an image/table. Choose the requested action, not words in the query.')
    document_types: list[str] = Field(default_factory=list, max_length=12)
    program: str | None = Field(default=None, max_length=160)
    cohort: str | None = Field(default=None, max_length=80)
    effective_on: str | None = None
    top_k: int = Field(default=8, ge=1, le=12)
    source_urls: list[str] = Field(default_factory=list, max_length=4)
    source_mode: Literal["SEARCH", "OVERVIEW"] = "SEARCH"

    @model_validator(mode="after")
    def validate_sources(self):
        self.source_urls = list(dict.fromkeys(canonical_source_url(value) for value in self.source_urls))
        if self.source_mode == "OVERVIEW" and not self.source_urls:
            raise ValueError("Tổng quan cần ít nhất một URL tài liệu cụ thể")
        return self


class OfficialDocumentEvidence(StrictModel):
    citation: AdvisorCitation
    retrieval_chunk_id: str
    retrieval_excerpt: str = Field(min_length=1)
    parent_context: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OfficialDocumentSearchData(StrictModel):
    mode: Literal["LEXICAL", "VECTOR", "HYBRID", "LEXICAL_FALLBACK", "SPARSE_RERANK"]
    evidence: list[OfficialDocumentEvidence] = Field(min_length=1)
    citation_report: CitationReport


class DocumentSourceLink(StrictModel):
    version_id: int = Field(gt=0)
    title: str
    source_url: str
    chunk_id: str
    excerpt: str = Field(min_length=1, max_length=96000)
    section: str | None = None
    page: int | None = None
    published_at: str | None = None
    embedded_urls: list[str] = Field(default_factory=list)
    retrieval_scores: RetrievalScores = Field(default_factory=RetrievalScores)
    metadata: dict[str, Any] = Field(default_factory=dict)
    navigation_links: list[dict[str, Any]] = Field(default_factory=list)


class OfficialDocumentSearchOutput(ToolOutput):
    data: OfficialDocumentSearchData | None = None
    reference_links: list[DocumentSourceLink] = Field(default_factory=list)
    reference_mode: Literal["LEXICAL", "VECTOR", "HYBRID", "LEXICAL_FALLBACK", "SPARSE_RERANK"] | None = None


class TuitionEstimateToolInput(ToolInput):
    """Values the user must supply for a tuition estimate.

    ``unit_price`` is intentionally absent.  The local audited rate registry is
    the only source for it, so a model cannot smuggle a price into a result.
    """

    program: str | None = Field(default=None, max_length=160)
    cohort: str | None = Field(default=None, max_length=80)
    credits: Decimal | None = None
    effective_on: str | None = None
    school_year: str | None = Field(default=None, pattern=r"^20\d{2}-20\d{2}$",
                                    description="Năm học người dùng nêu, dạng 2024-2025; bỏ trống = theo effective_on/hôm nay")


class TuitionEstimateToolData(StrictModel):
    quantity: Decimal
    unit_price: Decimal
    total: Decimal
    currency: Literal["VND"]
    rate_id: str
    citation: AdvisorCitation
    citation_report: CitationReport
    school_year: str | None = None
    rate_group: str | None = None


class TuitionEstimateToolOutput(ToolOutput):
    data: TuitionEstimateToolData | None = None


def _citation_from_retrieval_row(store: KnowledgeStore, row: dict[str, Any]) -> AdvisorCitation:
    """Cite the complete parent section, never an isolated child fragment.

    Child chunks are retrieval candidates and can begin after a negation or
    qualifier. The parent text is the server-owned extractive quote shown to a
    user and given to the deterministic chat renderer.
    """
    with store.read_connection() as db:
        source = db.execute("""SELECT c.id AS chunk_id,c.text,c.section,c.page_start,
            v.id AS version_id,v.document_id,v.title,v.source_url,
            m.effective_from,m.form_url,m.verification_status
            FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id
            JOIN knowledge_metadata_revisions m ON m.id=(
                SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1
            ) WHERE c.id=? AND c.version_id=?""",
            (row.get("parent_chunk_id") or row["chunk_id"], row["version_id"])).fetchone()
    if source is None:
        raise ValueError("Chunk retrieval không còn khớp document version")
    return AdvisorCitation(
        chunk_id=source["chunk_id"], document_id=source["document_id"],
        document_version_id=source["version_id"], document_title=source["title"],
        section=source["section"], page=source["page_start"], excerpt=source["text"],
        source_url=source["source_url"], form_url=source["form_url"],
        effective_from=source["effective_from"], verification_status=source["verification_status"],
        retrieval_scores=RetrievalScores(**{
            key: value for key, value in row.items()
            if key in {"bm25", "vector", "rrf", "reranker"} and isinstance(value, (int, float))
        }),
    )


_model_cache_lock = Lock()


def _local_embedder(model_path: str, model_id: str | None, max_tokens: int) -> LocalSentenceTransformer:
    """Keep the local model adapter stable across requests and never download it."""
    # lru_cache alone allows concurrent misses to construct duplicate adapters.
    with _model_cache_lock:
        return _cached_local_embedder(model_path, model_id, max_tokens)


@lru_cache(maxsize=4)
def _cached_local_embedder(model_path: str, model_id: str | None, max_tokens: int) -> LocalSentenceTransformer:
    from pathlib import Path
    return LocalSentenceTransformer(Path(model_path), model_id=model_id, max_tokens=max_tokens)


def _local_reranker(model_path: str) -> LocalCrossEncoder:
    with _model_cache_lock:
        return _cached_local_reranker(model_path)


@lru_cache(maxsize=4)
def _cached_local_reranker(model_path: str) -> LocalCrossEncoder:
    from pathlib import Path
    return LocalCrossEncoder(Path(model_path))


def _remote_models(settings) -> RemoteKnowledgeModels | None:
    endpoint = getattr(settings, "knowledge_inference_url", None)
    if not endpoint:
        return None
    token_file = getattr(settings, "knowledge_inference_token_file", None)
    if not token_file:
        raise ValueError("Chưa cấu hình inference token file")
    return RemoteKnowledgeModels(endpoint,
        getattr(settings, "knowledge_embedding_model_id", None),
        getattr(settings, "knowledge_reranker_model_id", None), token_file,
        timeout=getattr(settings, "knowledge_inference_timeout_seconds", 120))


class OfficialRetrievalUnavailable(RuntimeError):
    """Configured retrieval could not run; never substitute a different search mode."""


def _retrieve_official_documents(store: KnowledgeStore, data: OfficialDocumentSearchInput, *,
                                 review: bool = False, sparse_retry: bool = False) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Run the configured retrieval mode, failing explicitly if a model or index fails."""
    settings = get_settings()
    retriever = HybridRetriever(store)
    filters = {
        "document_types": data.document_types or None, "program": data.program,
        "cohort": data.cohort, "effective_on": data.effective_on, "top_k": data.top_k,
        "review": review, "source_urls": data.source_urls or None,
    }
    query = data.query
    if review:
        # Keep a source candidate pool until article/parent selection; top_k
        # is a document budget, not a budget for duplicate child fragments.
        filters["top_k"] = min(96, max(40, data.top_k * 4))
        from app.services.knowledge_navigation import normalized_navigation_query
        query = normalized_navigation_query(data.query)
    requested = "sparse_rerank" if sparse_retry else str(getattr(settings, "knowledge_retrieval_mode", "lexical")).lower()
    if requested == "lexical":
        return "LEXICAL", retriever.lexical(query, **filters), []
    model_path = getattr(settings, "knowledge_embedding_model_path", None)
    endpoint = getattr(settings, "knowledge_inference_url", None)
    if not model_path and not endpoint and not sparse_retry:
        raise OfficialRetrievalUnavailable("Chưa cấu hình embedding cho tìm kiếm")
    try:
        remote = _remote_models(settings)
        if sparse_retry:
            reranker_path = getattr(settings, "knowledge_reranker_model_path", None)
            if not reranker_path and not remote:
                raise OfficialRetrievalUnavailable("Chưa cấu hình reranker cho tìm kiếm")
            # Same native input/windowing and pool bound, with the sparse branch
            # alone. Only the bounded document graph selects this retry path.
            rows = retriever.hybrid(query, reranker=remote or _local_reranker(str(reranker_path)),
                reranker_top_k=max(20, data.top_k * 4) if review else None,
                search_intent=data.search_intent, **filters)
            return "SPARSE_RERANK", rows, []
        embedder = remote or _local_embedder(
            str(model_path), getattr(settings, "knowledge_embedding_model_id", None),
            max_tokens=getattr(settings, "knowledge_embedding_max_tokens", 128),
        )
        if requested == "vector":
            rows = retriever.vector(query, embedder, **filters)
            # ``vector`` returns an empty list when no row is eligible for the
            # requested scope/date.  That is a truthful empty vector search,
            # not an unavailable index and must not be relabelled as fallback.
            return "VECTOR", rows, []
        reranker_path = getattr(settings, "knowledge_reranker_model_path", None)
        if not reranker_path and not remote:
            raise OfficialRetrievalUnavailable("Chưa cấu hình reranker cho tìm kiếm")
        reranker = remote or _local_reranker(str(reranker_path))
        rows = retriever.hybrid(query, embedder, reranker,
                               reranker_top_k=max(20, data.top_k * 4) if review else None,
                               search_intent=data.search_intent, **filters)
        return "HYBRID", rows, []
    except (ImportError, RuntimeError, ValueError, OSError, sqlite3.OperationalError, KnowledgeStoreUnavailable) as exc:
        raise OfficialRetrievalUnavailable(
            "Dịch vụ tìm kiếm tài liệu chưa sẵn sàng. Không thể chạy đầy đủ embedding/reranker; "
            "vui lòng thử lại sau."
        ) from exc


def _overview_official_documents(store: KnowledgeStore, data: OfficialDocumentSearchInput) -> dict:
    retriever = HybridRetriever(store)
    rows, warnings = retriever.source_parents(
        data.source_urls, document_types=data.document_types or None,
        program=data.program, cohort=data.cohort, effective_on=data.effective_on)
    _, unknown = retriever.resolve_source_urls(data.source_urls)
    warnings.extend("Chưa có tài liệu trong kho cho URL: " + value for value in unknown)
    from app.services.knowledge_metadata import metadata_for_chunk
    from app.services.knowledge_navigation import trusted_source_reference, official_article_url
    from app.services.knowledge_chunking import source_links
    from app.services.form_layout import with_native_word
    references, pairs = [], []
    with store.read_connection() as db:
        for row in rows:
            metadata = metadata_for_chunk(db, row['version_id'], row['chunk_id'])
            if (metadata.get('metadata_revision_id') != row['metadata_revision_id']
                    or metadata.get('verification_status') != row['verification_status']
                    or metadata.get('superseded_by_version_id')
                    or (metadata.get('chunking') and not metadata['chunking'].get('active'))):
                warnings.append('Metadata nguồn đã thay đổi trong lúc đọc; mục đó chưa được dùng.')
                continue
            metadata = with_native_word(metadata, get_settings().knowledge_rag_path.parent / 'artifacts')
            metadata['retrieval_selection'] = {'strategy': 'source-overview',
                                               'search_intent': data.search_intent,
                                               'parent_ordinal': row['ordinal'],
                                               'coverage': row['overview_coverage']}
            if row['verification_status'] == 'VERIFIED':
                pairs.append((row, _citation_from_retrieval_row(store, row), metadata))
                continue
            origins = []
            if metadata.get('kind') == 'ATTACHMENT':
                for article_id in metadata.get('source_article_ids', []):
                    origin = db.execute("""SELECT v.source_url FROM knowledge_document_versions v
                        JOIN knowledge_documents d ON d.id=v.document_id
                        JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id)
                            FROM knowledge_metadata_revisions WHERE version_id=v.id)
                        WHERE d.kind='ARTICLE' AND v.source_document_id=?
                        AND v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)
                        AND m.verification_status != 'REVOKED' AND m.revoked_at IS NULL
                        AND m.superseded_by_version_id IS NULL""", ('article-' + str(article_id),)).fetchone()
                    if origin and official_article_url(origin['source_url']):
                        origins.append(origin['source_url'])
            metadata['origin_article_urls'] = list(dict.fromkeys(origins))
            reference = {key: row[key] for key in ('version_id', 'title', 'source_url', 'published_at',
                                                 'chunk_id', 'excerpt', 'section', 'page')}
            reference.update(metadata=metadata, retrieval_scores={}, navigation_links=[],
                             embedded_urls=list(dict.fromkeys(link['url'] for link in source_links(row['excerpt']))))
            if trusted_source_reference(reference):
                references.append(reference)
            else:
                warnings.append('Một mục nguồn chưa đáp ứng kiểm tra provenance nên chưa được dùng trong tổng quan.')
    evidence, report = [], None
    if pairs:
        citations = [citation for _, citation, _ in pairs]
        report = verify_extractive_claims(
            store, [citation.excerpt for citation in citations], citations,
            program=data.program, cohort=data.cohort, effective_on=data.effective_on)
        if report.status == 'VERIFIED':
            evidence = [OfficialDocumentEvidence(citation=citation, retrieval_chunk_id=row['chunk_id'],
                        retrieval_excerpt=row['excerpt'], parent_context=citation.excerpt, metadata=metadata)
                        for row, citation, metadata in pairs]
        else:
            warnings.extend(report.issues)
    if not references and not evidence:
        return _output(OfficialDocumentSearchOutput, status='UNKNOWN', warnings=warnings,
                       missing_data=['Không có nội dung nguồn còn phù hợp trong kho cho URL đã chỉ định'])
    accepted_metadata = [ref['metadata'] for ref in references] + [item.metadata for item in evidence]
    covered_documents = {metadata['document_id'] for metadata in accepted_metadata}
    missing_urls = [url for url in data.source_urls
                    if not covered_documents.intersection(retriever.resolve_source_urls([url])[0])]
    for metadata in accepted_metadata:
        coverage = metadata['retrieval_selection']['coverage']
        coverage.update(missing_source_urls=missing_urls,
                        complete=coverage['complete'] and not missing_urls)
    return OfficialDocumentSearchOutput(
        status='NEEDS_REVIEW' if references or (report and report.status != 'VERIFIED') else 'OK',
        data=(OfficialDocumentSearchData(mode='LEXICAL', evidence=evidence, citation_report=report)
              if evidence else None), reference_links=references,
        reference_mode='LEXICAL' if references else None, warnings=warnings,
        provenance=sorted({row['source_url'] for row in references}
                          | {item.citation.source_url for item in evidence}),
        missing_data=['Nguồn đã lưu chưa được xác minh hiệu lực hiện hành.'] if references else [],
    ).model_dump(mode='json')


def search_official_documents(ctx, data: OfficialDocumentSearchInput) -> dict:
    store = knowledge_store_from_settings(get_settings())
    retrieval_options = {"sparse_retry": True} if getattr(ctx, "document_retry", False) else {}
    try:
        if data.source_mode == 'OVERVIEW':
            return _overview_official_documents(store, data)
        mode, rows, warnings = _retrieve_official_documents(store, data, **retrieval_options)
        if data.source_urls:
            _, unknown = HybridRetriever(store).resolve_source_urls(data.source_urls)
            warnings.extend("Chưa có tài liệu trong kho cho URL: " + value for value in unknown)
    except OfficialRetrievalUnavailable:
        return _output(OfficialDocumentSearchOutput, status="ERROR", missing_data=[
            "Dịch vụ tìm kiếm tài liệu chưa sẵn sàng. Vui lòng thử lại sau."
        ])
    except (FileNotFoundError, sqlite3.OperationalError, KnowledgeStoreUnavailable):
        return _output(OfficialDocumentSearchOutput, status="UNKNOWN", missing_data=["Chưa có kho RAG đã tạo/index ở đường dẫn cấu hình"])
    except ValueError as exc:
        return _output(OfficialDocumentSearchOutput, status="INVALID_ARGUMENTS", missing_data=[str(exc)])
    if not rows:
        try:
            review_mode, candidates, review_warnings = _retrieve_official_documents(store, data, review=True, **retrieval_options)
            warnings = list(dict.fromkeys([*warnings, *review_warnings]))
            links = HybridRetriever(store).discover_source_links(
                data.query, top_k=(data.top_k if retrieval_options and data.search_intent == 'CONTENT'
                                   else min(data.top_k, 5)), candidates=candidates,
                search_intent=data.search_intent,
                source_urls=data.source_urls or None, document_types=data.document_types or None,
                program=data.program, cohort=data.cohort, effective_on=data.effective_on)
        except OfficialRetrievalUnavailable:
            return _output(OfficialDocumentSearchOutput, status="ERROR", missing_data=[
                "Dịch vụ tìm kiếm tài liệu chưa sẵn sàng. Vui lòng thử lại sau."
            ])
        except (FileNotFoundError, sqlite3.OperationalError, KnowledgeStoreUnavailable, ValueError):
            return _output(OfficialDocumentSearchOutput, status="UNKNOWN", warnings=warnings,
                           missing_data=["Không thể đối chiếu nội dung nguồn trong kho RAG"])
        if links:
            from app.services.form_layout import with_native_word
            for link in links:
                link['metadata'] = with_native_word(link.get('metadata') or {},
                    get_settings().knowledge_rag_path.parent / 'artifacts')
            return OfficialDocumentSearchOutput(
                status="NEEDS_REVIEW", reference_links=links, reference_mode=review_mode, warnings=warnings,
                missing_data=["Nguồn đã lưu chưa được xác minh hiệu lực hiện hành."],
            ).model_dump(mode="json")
        return _output(OfficialDocumentSearchOutput, status="UNKNOWN", warnings=warnings,
                       missing_data=["Không có tài liệu VERIFIED còn hiệu lực và phù hợp phạm vi; kho hiện có thể vẫn NEEDS_REVIEW"])
    try:
        pairs = []
        seen_parents: set[tuple[str, int]] = set()
        for row in rows:
            citation = _citation_from_retrieval_row(store, row)
            identity = (citation.chunk_id, citation.document_version_id)
            if identity not in seen_parents:
                pairs.append((row, citation))
                seen_parents.add(identity)
        oversized = [citation for _, citation in pairs if len(citation.excerpt) > 6_000]
        pairs = [(row, citation) for row, citation in pairs if len(citation.excerpt) <= 6_000]
        if not pairs:
            return _output(OfficialDocumentSearchOutput, status="NEEDS_INPUT", warnings=warnings,
                           missing_data=["Mục tài liệu phù hợp quá dài để trích nguyên văn an toàn; hãy nêu rõ điều hoặc cụm từ cần tìm"])
        if oversized:
            warnings.append("Đã bỏ mục quá dài thay vì cắt fragment có thể mất ngữ cảnh")
        rows, citations = zip(*pairs)
        rows, citations = list(rows), list(citations)
        report = verify_extractive_claims(
            store, [citation.excerpt for citation in citations], citations,
            program=data.program, cohort=data.cohort, effective_on=data.effective_on,
        )
    except (FileNotFoundError, ValueError) as exc:
        return _output(OfficialDocumentSearchOutput, status="UNKNOWN", warnings=warnings,
                       missing_data=[f"Không thể xác minh citation: {exc}"])
    if report.status != "VERIFIED":
        # A document answer is never OK until all server-generated citations
        # survive the strict extractor check. Keep conflict separate from lack
        # of evidence so the UI and finalizer can surface NEEDS_REVIEW.
        status: ToolStatus = "NEEDS_REVIEW" if report.status == "NEEDS_REVIEW" else "UNKNOWN"
        return _output(OfficialDocumentSearchOutput, status=status, warnings=warnings,
                       missing_data=report.issues or ["Citation chưa đủ điều kiện sử dụng"],
                       provenance=sorted({citation.source_url for citation in citations}))
    evidence = [OfficialDocumentEvidence(
        citation=citation, retrieval_chunk_id=str(row["chunk_id"]),
        retrieval_excerpt=str(row["excerpt"]), parent_context=citation.excerpt,
    ) for row, citation in zip(rows, citations)]
    from app.services.knowledge_metadata import metadata_for_chunk
    with store.read_connection() as db:
        for item in evidence:
            item.metadata = metadata_for_chunk(db, item.citation.document_version_id, item.citation.chunk_id)
            from app.services.form_layout import with_native_word
            item.metadata = with_native_word(item.metadata, get_settings().knowledge_rag_path.parent / 'artifacts')
    return _output(OfficialDocumentSearchOutput, data=OfficialDocumentSearchData(
        mode=mode, evidence=evidence, citation_report=report,
    ), warnings=warnings, provenance=sorted({citation.source_url for citation in citations}))


def calculate_tuition(ctx, data: TuitionEstimateToolInput) -> dict:
    """Estimate tuition from a source-checked rate (registry or notice table), never an LLM-provided price."""
    store = knowledge_store_from_settings(get_settings())
    result = estimate_tuition(store, TuitionEstimateInput(
        program=data.program,
        cohort=data.cohort,
        credits=data.credits,
        effective_on=data.effective_on,
        school_year=data.school_year,
    ))
    if result.status == "NEEDS_INPUT":
        return _output(TuitionEstimateToolOutput, status="NEEDS_INPUT",
                       missing_data=result.missing_data, warnings=result.issues, assumptions=result.assumptions)
    has_figure = (result.quantity is not None and result.unit_price is not None and result.total is not None
                  and result.citation is not None and result.citation_report is not None and bool(result.rate_id))
    if result.status == "NEEDS_REVIEW" and not has_figure:
        return _output(TuitionEstimateToolOutput, status="NEEDS_REVIEW",
                       missing_data=result.issues or ["Đơn giá học phí cần được rà soát"],
                       provenance=[result.citation.source_url] if result.citation else [])
    if result.status not in ("VERIFIED", "NEEDS_REVIEW"):
        return _output(TuitionEstimateToolOutput, status="UNKNOWN",
                       missing_data=result.missing_data or result.issues
                       or ["Chưa có đơn giá học phí phù hợp"], assumptions=result.assumptions)

    # The service is the verifier boundary.  Do not turn a malformed result into an answer.
    if not has_figure or (result.status == "VERIFIED" and result.citation_report.status != "VERIFIED"):
        return _output(TuitionEstimateToolOutput, status="UNKNOWN",
                       missing_data=["Kết quả đơn giá thiếu evidence/citation"])
    # NEEDS_REVIEW with a figure: the source notice is in the archive but its metadata is not
    # reviewed yet. The figure is returned with that status so the answer must say so.
    return _output(TuitionEstimateToolOutput, status="OK" if result.status == "VERIFIED" else "NEEDS_REVIEW",
                   data=TuitionEstimateToolData(
        quantity=result.quantity, unit_price=result.unit_price, total=result.total,
        currency=result.currency, rate_id=result.rate_id, citation=result.citation,
        citation_report=result.citation_report, school_year=result.school_year, rate_group=result.rate_group,
    ), warnings=result.issues, assumptions=result.assumptions, provenance=[result.citation.source_url])


class ClassScheduleInput(ToolInput):
    scope: Literal["TODAY", "TOMORROW", "THIS_WEEK", "NEXT_WEEK", "NEXT_CLASS", "DATE", "ALL"] = "TODAY"
    target_date: date | None = None
    weekday: int | None = Field(
        default=None, ge=0, le=6,
        description="Lọc thứ trong tuần: 0=Thứ 2 ... 6=Chủ nhật",
    )

    @model_validator(mode="after")
    def date_scope_needs_date(self):
        if self.scope == "DATE" and self.target_date is None:
            raise ValueError("DATE cần target_date")
        if self.scope != "DATE" and self.target_date is not None:
            raise ValueError("target_date chỉ dùng với scope DATE")
        return self


class ClassScheduleData(StrictModel):
    scope: str
    timezone: str
    range_start: str | None = None
    range_end: str | None = None
    count: int = Field(ge=0)
    classes: list[dict[str, Any]] = Field(default_factory=list)
    reminder_text: str


class ClassScheduleOutput(ToolOutput):
    data: ClassScheduleData | None = None


def _output(model: type[ToolOutput], *, status: ToolStatus = "OK", data=None,
            missing_data=(), assumptions=(), warnings=(), provenance=()) -> dict:
    return model(status=status, data=data, missing_data=list(missing_data),
                 assumptions=list(assumptions), warnings=list(warnings),
                 provenance=list(provenance)).model_dump(mode="json")


def get_class_schedule(ctx, data: ClassScheduleInput) -> dict:
    from app.agents.session_store import session_store
    from app.services.schedule import query_schedule
    owner_key = session_store.schedule_key(ctx.session_id)
    result = query_schedule(
        ctx.db,
        owner_key,
        data.scope,
        target_date=data.target_date,
        weekday=data.weekday,
    )
    return _output(
        ClassScheduleOutput,
        data=ClassScheduleData(**result),
        warnings=[] if result["count"] else ["Không có ca học trong khoảng thời gian được hỏi"],
        provenance=["Lịch học đã được người dùng xem trước và lưu trong ứng dụng"],
    )


from app.services.knowledge_catalog import CatalogRequest, CatalogPage, CATALOG_ERRORS, list_catalog


class KnowledgeCatalogOutput(ToolOutput):
    data: CatalogPage | None = None


def list_knowledge_catalog(ctx, data: CatalogRequest) -> dict:
    try:
        page = list_catalog(knowledge_store_from_settings(get_settings()), data)
    except CATALOG_ERRORS:
        return _output(KnowledgeCatalogOutput, status="UNKNOWN",
                       missing_data=["Chưa truy cập được danh mục tài liệu đã lưu."])
    return KnowledgeCatalogOutput(status="OK", data=page,
        provenance=["Danh mục nguồn đang lưu; không xác nhận hiệu lực hoặc quyền áp dụng."]).model_dump(mode="json")


def build_definitions(definition_type):
    return [
        definition_type("list_knowledge_catalog", "Đếm, liệt kê và lọc tên tài liệu/biểu mẫu đang lưu theo nhóm, có phân trang. Dùng khi hỏi kho có gì, bao nhiêu, muốn xem danh sách để chọn; không dùng search top-k để đếm. Không trả nội dung hoặc kết luận quy định. group=None chỉ hiện số theo nhóm; chọn nhóm hoặc ALL để xem tên.", CatalogRequest, list_knowledge_catalog, output_model=KnowledgeCatalogOutput),
        definition_type("search_official_documents", "Tìm nội dung văn bản, thủ tục và biểu mẫu trong kho tài liệu chính thức. Dùng cho câu hỏi về nội dung nguồn chung, không cần hồ sơ học tập cá nhân. Python kiểm tra provenance/citation trước khi trả OK. Nguồn chưa review chỉ là trích đoạn và ảnh tham khảo, giữ NEEDS_REVIEW, không xác nhận hiệu lực hay quyền lợi.", OfficialDocumentSearchInput, search_official_documents, output_model=OfficialDocumentSearchOutput),
        definition_type("calculate_tuition", "Ước tính học phí bằng số tín chỉ nhân với đúng một đơn giá VND/tín chỉ đã được audit trong kho local. Chỉ nhận program, cohort, credits và effective_on; không bao giờ nhận unit_price. Thiếu dữ liệu trả NEEDS_INPUT.", TuitionEstimateToolInput, calculate_tuition, output_model=TuitionEstimateToolOutput),
        definition_type("get_class_schedule", "Đọc lịch học người dùng đã xác nhận để trả lời hôm nay, ngày mai, tuần này, tuần sau, ngày cụ thể hoặc buổi học tiếp theo. Không suy đoán từ kế hoạch môn học.", ClassScheduleInput, get_class_schedule, output_model=ClassScheduleOutput),
    ]
