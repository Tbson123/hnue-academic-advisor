"""Local hybrid retrieval over the immutable RAG archive.

Semantic models are deliberately optional and load only from explicit local
directories.  FTS remains usable when no model artifact is installed.
"""
from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import re
import hashlib
from threading import Lock
from typing import Any, Protocol
from urllib.parse import urlsplit

from app.services.knowledge_store import KnowledgeStore, table_exists
from app.services.knowledge_chunking import source_links
from app.services.knowledge_sources import canonical_source_url
from app.services.knowledge_navigation import SearchIntent

_local_inference_lock = Lock()


class Embedder(Protocol):
    model_id: str
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class VectorIndexUnavailable(RuntimeError):
    """The requested model has no complete vector index for eligible chunks."""


class LocalSentenceTransformer:
    """SentenceTransformer adapter with an explicit token-windowing identity.

    ``SentenceTransformer.encode`` receives text, rather than pre-tokenized
    tensors.  We use tokenizer offsets to split source text while checking the
    actual sequence for every window before encoding.  A window which cannot
    fit is an error; silently letting the model truncate it would make an
    indexed vector claim to cover text it did not see.
    """

    POOLING_POLICY = "source-token-weighted-window-mean-v2"

    def __init__(self, model_path: Path, model_id: str | None = None, max_tokens: int = 128, batch_size: int | None = None):
        if not model_path.is_dir():
            raise RuntimeError(f"Không có local embedding model: {model_path}")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens phải là số nguyên dương")
        fingerprint = self._fingerprint(model_path)
        # The vector index key must change when either its model artifacts or
        # the window pooling policy changes.
        self.model_path = model_path
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.model_id = (
            f"{model_id or model_path.name}@{fingerprint}:"
            f"{self.POOLING_POLICY}:max_tokens={max_tokens}"
        )
        self._model = None

    @staticmethod
    def _is_fingerprint_artifact(path: Path, root: Path) -> bool:
        """Exclude mutable download/cache noise, never model artifacts."""
        relative = path.relative_to(root)
        parts = [part.casefold() for part in relative.parts]
        name = parts[-1]
        if any(part in {".cache", "cache", "__pycache__"} for part in parts[:-1]):
            return False
        if name.startswith("readme") or name.endswith(".lock"):
            return False
        # Hugging Face leaves these while a download is incomplete.  They are
        # not model inputs and must not produce a different vector namespace.
        if "incomplete" in name or name.endswith((".part", ".tmp")):
            return False
        return True

    @classmethod
    def _fingerprint(cls, model_path: Path) -> str:
        # Do not cache this from mtime/size: a same-sized replacement can keep
        # both and would otherwise reuse vectors created by different weights.
        files = [
            path for path in sorted(model_path.rglob("*"))
            if path.is_file() and cls._is_fingerprint_artifact(path, model_path)
        ]
        if not files:
            raise RuntimeError(f"Không có artifact model local: {model_path}")
        digest = hashlib.sha256()
        for path in files:
            digest.update(str(path.relative_to(model_path)).replace("\\", "/").encode("utf-8"))
            digest.update(b"\0")
            content_digest = hashlib.sha256()
            # Weight files are large enough that read_bytes() creates an
            # unnecessary second in-memory copy during service construction.
            with path.open("rb") as artifact:
                for block in iter(lambda: artifact.read(1024 * 1024), b""):
                    content_digest.update(block)
            digest.update(content_digest.digest())
            digest.update(b"\0")
        return digest.hexdigest()[:16]

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(str(self.model_path), local_files_only=True, trust_remote_code=False)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        # Loading and tokenization/inference share the same mutable local model.
        with _local_inference_lock:
            return self._encode(texts)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        model_limit = getattr(model, "max_seq_length", self.max_tokens)
        try:
            limit = min(self.max_tokens, int(model_limit))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_seq_length của embedding model không hợp lệ") from exc
        if limit <= 0:
            raise ValueError("max_seq_length của embedding model phải dương")
        tokenizer = model.tokenizer
        try:
            special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
        except (AttributeError, TypeError, ValueError):
            # All supported Hugging Face tokenizers expose this method.  Do not
            # guess two special tokens when an adapter cannot describe its limit.
            raise ValueError("Tokenizer không cho biết số special token")
        content_limit = limit - special_tokens
        if content_limit <= 0:
            raise ValueError("Giới hạn token không đủ cho special token của model")

        try:
            tokenized = tokenizer(
                texts, add_special_tokens=False, truncation=False,
                return_offsets_mapping=True, verbose=False,
            )
            raw_input_ids = tokenized["input_ids"]
            offset_mappings = tokenized["offset_mapping"]
        except (KeyError, NotImplementedError, TypeError, ValueError) as exc:
            raise ValueError("Tokenizer embedding phải hỗ trợ offset mapping để chia window an toàn") from exc
        if len(raw_input_ids) != len(texts) or len(offset_mappings) != len(texts):
            raise ValueError("Tokenizer trả số văn bản không khớp input")
        windows: list[str] = []
        spans: list[tuple[int, int, list[int]]] = []
        for source, ids, offsets in zip(texts, raw_input_ids, offset_mappings):
            if not isinstance(ids, list) or not isinstance(offsets, list) or len(ids) != len(offsets):
                raise ValueError("Tokenizer trả input_ids không hợp lệ")
            start = len(windows)
            lengths: list[int] = []
            # Preserve source characters, including at a WordPiece/SentencePiece
            # boundary.  Decoding arbitrary token slices and tokenizing again is
            # not invertible at those boundaries, and can reject valid corpus
            # text.  Offsets let us split the original text instead.
            position = 0
            token_position = 0
            while position < len(source) or (not ids and not windows[start:]):
                while token_position < len(offsets) and offsets[token_position][1] <= position:
                    token_position += 1
                if token_position >= len(offsets):
                    # Whitespace after the final content token is retained in
                    # the last valid source slice whenever possible.
                    remaining = source[position:]
                    if windows[start:] and self._fits_model_limit(tokenizer, windows[-1] + remaining, limit):
                        windows[-1] += remaining
                    elif remaining or not windows[start:]:
                        if not self._fits_model_limit(tokenizer, remaining, limit):
                            raise ValueError("Không thể biểu diễn window embedding trong giới hạn token mà không truncation")
                        windows.append(remaining)
                        lengths.append(1)
                    break
                end_token = min(token_position + content_limit - 1, len(offsets) - 1)
                end = int(offsets[end_token][1])
                if end <= position or end > len(source):
                    raise ValueError("Tokenizer trả offset mapping không hợp lệ")
                # A tokenizer may add a boundary token when a substring begins
                # inside a word.  Reduce the source slice until its *actual*
                # encoded sequence fits, never relying on model truncation.
                while end_token >= token_position and not self._fits_model_limit(tokenizer, source[position:end], limit):
                    end_token -= 1
                    if end_token >= token_position:
                        end = int(offsets[end_token][1])
                if end_token < token_position or end <= position:
                    raise ValueError("Không thể biểu diễn window embedding trong giới hạn token mà không truncation")
                windows.append(source[position:end])
                lengths.append(max(1, end_token - token_position + 1))
                position = end
                token_position = end_token + 1
            spans.append((start, len(windows), lengths))
        encode_options = {"batch_size": self.batch_size} if self.batch_size is not None else {}
        encoded = model.encode(windows, normalize_embeddings=True, convert_to_numpy=True, **encode_options)
        if len(encoded) != len(windows):
            raise ValueError("Embedding model trả số vector không khớp window")
        result = []
        for start, end, lengths in spans:
            rows = [_finite_nonzero_vector(row, "Embedding model trả vector không hợp lệ") for row in encoded[start:end]]
            if not rows or any(len(row) != len(rows[0]) for row in rows):
                raise ValueError("Embedding model trả vector khác số chiều")
            total_weight = sum(lengths)
            vector = [
                sum(weight * row[index] for weight, row in zip(lengths, rows)) / total_weight
                for index in range(len(rows[0]))
            ]
            norm = math.sqrt(sum(value*value for value in vector))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("Embedding window gộp thành vector không hợp lệ")
            result.append([value / norm for value in vector])
        return result

    @staticmethod
    def _fits_model_limit(tokenizer: Any, text: str, limit: int) -> bool:
        encoded = tokenizer([text], add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
        return isinstance(encoded, list) and len(encoded) == 1 and len(encoded[0]) <= limit


class LocalCrossEncoder:
    def __init__(self, model_path: Path, batch_size: int = 8):
        self.batch_size = batch_size
        if not model_path.is_dir():
            raise RuntimeError(f"Không có local reranker model: {model_path}")
        self.model_path, self._model = model_path, None

    def score(self, query: str, texts: list[str]) -> list[float]:
        with _local_inference_lock:
            return self._score(query, texts)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(str(self.model_path), local_files_only=True, trust_remote_code=False)
        pairs, spans = [], []
        for text in texts:
            start = len(pairs)
            pairs.extend((query, window) for window in self._windows(query, text))
            spans.append((start, len(pairs)))
        try:
            # Smaller CPU batches bound activation memory; every window is still scored.
            scores = [float(value) for value in self._model.predict(pairs, batch_size=self.batch_size)]
        except (TypeError, ValueError) as exc:
            raise ValueError("Reranker trả score không hợp lệ") from exc
        if len(scores) != len(pairs) or not all(math.isfinite(value) for value in scores):
            raise ValueError("Reranker trả score không hợp lệ")
        # A long atomic row/link remains one citation, but every retrieval
        # window is scored. No tail is silently discarded by the cross encoder.
        return [max(scores[start:end]) for start, end in spans]

    def _windows(self, query: str, text: str) -> list[str]:
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            # Minimal injected adapters used by contract tests have no tokenizer.
            return [text]
        limits = [getattr(self._model, "max_length", None), getattr(tokenizer, "model_max_length", None)]
        limits = [int(value) for value in limits if value and 0 < int(value) < 1000000]
        if not limits:
            raise ValueError("Reranker không cho biết giới hạn token")
        limit = min(limits)
        def token_count(document):
            return len(tokenizer(query, document, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
        if token_count(text) <= limit:
            return [text]
        budget = limit - token_count("")
        if budget <= 0:
            raise ValueError("Câu hỏi vượt giới hạn token của reranker")
        try:
            offsets = tokenizer(text, add_special_tokens=False, truncation=False,
                                return_offsets_mapping=True, verbose=False)["offset_mapping"]
        except (KeyError, NotImplementedError, TypeError, ValueError) as exc:
            raise ValueError("Tokenizer reranker không hỗ trợ offset mapping") from exc
        windows, position, token_position = [], 0, 0
        while position < len(text):
            while token_position < len(offsets) and offsets[token_position][1] <= position:
                token_position += 1
            if token_position == len(offsets):
                tail = text[position:]
                if windows and token_count(windows[-1] + tail) <= limit:
                    windows[-1] += tail
                elif tail:
                    windows.append(tail)
                break
            end_token = min(token_position + budget - 1, len(offsets) - 1)
            end = int(offsets[end_token][1])
            while end_token >= token_position and token_count(text[position:end]) > limit:
                end_token -= 1
                if end_token >= token_position:
                    end = int(offsets[end_token][1])
            if end_token < token_position or not position < end <= len(text):
                raise ValueError("Không thể tạo window reranker trong giới hạn token")
            windows.append(text[position:end])
            position, token_position = end, end_token + 1
        if not windows or any(token_count(window) > limit for window in windows):
            raise ValueError("Window reranker vượt giới hạn token")
        return windows


def _match_query(query: str) -> str:
    tokens = re.findall(r"[\wÀ-ỹ]+", query, re.UNICODE)
    if not tokens:
        raise ValueError("Câu hỏi không có từ khóa để tìm tài liệu")
    return " OR ".join(f'"{token.replace(chr(34), "")}"' for token in dict.fromkeys(tokens))


def _scope_sql(program: str | None, cohort: str | None) -> tuple[str, list[Any]]:
    if program is None:
        return "m.scope='GLOBAL'", []
    if cohort is None:
        return "(m.scope='GLOBAL' OR (m.scope='PROGRAM' AND m.program=?))", [program]
    return "(m.scope='GLOBAL' OR (m.scope='PROGRAM' AND m.program=?) OR (m.scope='PROGRAM_COHORT' AND m.program=? AND m.cohort=?))", [program, program, cohort]


def _finite_nonzero_vector(values: Any, message: str) -> list[float]:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    norm = math.sqrt(sum(value * value for value in vector))
    if not vector or not all(math.isfinite(value) for value in vector) or not math.isfinite(norm) or norm == 0:
        raise ValueError(message)
    return vector


class HybridRetriever:
    def __init__(self, store: KnowledgeStore):
        self.store = store

    def resolve_source_urls(self, source_urls: list[str]) -> tuple[list[str], list[str]]:
        requested = {canonical_source_url(value): value for value in source_urls}
        matched: dict[str, set[str]] = {value: set() for value in requested}
        with self.store.read_connection() as db:
            rows = db.execute("""SELECT v.document_id,v.source_url,d.canonical_source_url
                FROM knowledge_document_versions v JOIN knowledge_documents d ON d.id=v.document_id""")
            for row in rows:
                for value in (row['source_url'], row['canonical_source_url']):
                    try:
                        identity = canonical_source_url(value)
                    except ValueError:
                        continue
                    if identity in matched:
                        matched[identity].add(row['document_id'])
        return (sorted(set().union(*matched.values())) if matched else [],
                [requested[value] for value, documents in matched.items() if not documents])

    def _source_sql(self, source_urls: list[str] | None) -> tuple[str, list[Any]]:
        if not source_urls:
            return '', []
        documents, _ = self.resolve_source_urls(source_urls)
        if not documents:
            return ' AND 1=0', []
        return (" AND v.document_id IN (" + ','.join('?' * len(documents)) + ")"
                " AND v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)", documents)

    def source_parents(self, source_urls: list[str], *, document_types: list[str] | None = None,
                       program: str | None = None, cohort: str | None = None,
                       effective_on: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """Read complete active sections in source order, independently of query rank."""
        if not source_urls:
            raise ValueError("Tổng quan cần ít nhất một URL tài liệu cụ thể")
        source_sql, source_values = self._source_sql(source_urls)
        filters = dict(document_types=document_types, program=program, cohort=cohort,
                       effective_on=effective_on, include_attachments=True)
        verified, verified_values = self._eligible(**filters)
        review, review_values = self._eligible(review=True, **filters)
        with self.store.read_connection() as db:
            rows = db.execute("""SELECT c.id chunk_id,c.parent_chunk_id,c.text excerpt,c.section,
                c.page_start page,c.ordinal,v.id version_id,v.title,v.source_url,v.published_at,
                m.verification_status,m.id metadata_revision_id FROM knowledge_chunks c
                JOIN knowledge_document_versions v ON v.id=c.version_id
                JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id)
                    FROM knowledge_metadata_revisions WHERE version_id=v.id)
                WHERE c.level='PARENT' AND v.conversion_status='EXTRACTED' AND ((""" + verified + ') OR (' + review + '))'
                + source_sql + ' AND ' + self.store.active_chunk_sql(db)
                + ' ORDER BY v.id,c.ordinal,c.id', [*verified_values, *review_values, *source_values])
            selected, size, omitted = [], 0, 0
            for row in rows:
                if len(selected) >= 128 or size + len(row['excerpt']) > 96000:
                    omitted += 1
                    continue
                selected.append(dict(row))
                size += len(row['excerpt'])
        coverage = {'complete': omitted == 0, 'available_parents': len(selected) + omitted,
                    'included_parents': len(selected), 'omitted_parents': omitted,
                    'included_characters': size, 'parent_limit': 128, 'character_limit': 96000}
        for row in selected:
            row['overview_coverage'] = coverage
        warnings = ([f"Chỉ đọc được {len(selected)} mục trong giới hạn 128 mục/96000 ký tự; "
                     f"còn {omitted} mục chưa được đưa vào tổng quan."] if omitted else [])
        return selected, warnings

    def discover_source_links(self, query: str, *, top_k: int = 5,
                              search_intent: SearchIntent = 'CONTENT',
                              candidates: list[dict[str, Any]] | None = None,
                              source_urls: list[str] | None = None,
                              document_types: list[str] | None = None, program: str | None = None,
                              cohort: str | None = None, effective_on: str | None = None) -> list[dict[str, Any]]:
        """Quote stored source text, without certifying that its policy applies."""
        # Ranking is shared with the verified branch. Re-read the selected
        # parents below so neither stale metadata nor caller text becomes evidence.
        if candidates is None:
            candidates = self.hybrid(query, review=True, top_k=max(top_k * 4, 20),
                                     search_intent=search_intent,
                                     reranker_top_k=max(top_k * 4, 20), source_urls=source_urls,
                                     document_types=document_types, program=program, cohort=cohort,
                                     effective_on=effective_on)
        from app.services.knowledge_navigation import (document_list_score, is_document_list_query,
                                                        navigation_link_candidates)
        from app.services.knowledge_navigation import attachment_reference_score, attachment_identifiers_match, trusted_source_reference, official_article_url, source_scope_matches_query, preview_reference_score, _fold
        form = search_intent == 'FORM'
        preview_requested = search_intent == 'PREVIEW'
        navigation = search_intent in {'FORM', 'LINK', 'PREVIEW'}
        document_list = navigation and is_document_list_query(query)
        with self.store.read_connection() as db:
            rows = []
            seen_parents = set()
            candidate_versions = {}
            active_sql = self.store.active_chunk_sql(db, 'c')
            reviewed_source_sql = ("(SELECT source_json FROM knowledge_reviewed_chunks WHERE chunk_id=COALESCE(p.id,c.id))"
                                   if table_exists(db, 'knowledge_reviewed_chunks') else "NULL")
            source_sql = "SELECT " + reviewed_source_sql + """ reviewed_source_json,
                    d.kind, v.id version_id, v.title, v.source_url, v.published_at,
                    COALESCE(p.id,c.id) chunk_id, COALESCE(p.text,c.text) excerpt,
                    COALESCE(p.section,c.section) section, COALESCE(p.page_start,c.page_start) page
                FROM knowledge_chunks c
                LEFT JOIN knowledge_chunks p ON p.id=c.parent_chunk_id AND p.version_id=c.version_id
                JOIN knowledge_document_versions v ON v.id=c.version_id
                JOIN knowledge_documents d ON d.id=v.document_id
                JOIN knowledge_metadata_revisions m ON m.id=(
                    SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1)
                WHERE """
            eligible_sql, eligible_values = self._eligible(
                review=True, include_attachments=True, source_urls=source_urls,
                document_types=document_types, program=program, cohort=cohort, effective_on=effective_on)
            source_sql += eligible_sql + ' AND ' + active_sql + ' AND (p.id IS NULL OR ' + self.store.active_chunk_sql(db, 'p') + ')'
            for candidate in candidates:
                row = db.execute(source_sql + ' AND c.id=? AND c.version_id=?',
                                 [*eligible_values, candidate['chunk_id'], candidate['version_id']]).fetchone()
                if row is not None:
                    scores = {key: candidate[key] for key in ('bm25', 'vector', 'rrf', 'reranker')
                              if key in candidate}
                    ranks = {key: candidate[key] for key in ('rrf_rank', 'reranker_rank') if key in candidate}
                    candidate_versions.setdefault(row['version_id'], (scores, ranks))
                    identity = (row['version_id'], row['chunk_id'])
                    if identity in seen_parents:
                        continue
                    seen_parents.add(identity)
                    rows.append(dict(row) | {'retrieval_scores': scores, 'retrieval_ranks': ranks,
                                             'expanded_from_article': False})
            ranked_parents = set(seen_parents)
            if form:
                # The form archive is small. Check every active attachment so a
                # conversational preface cannot push the exact filename out of
                # the semantic candidate window. Files admitted only by ranking
                # require semantic review before their images can be presented.
                for row in db.execute(source_sql +
                                      " AND d.kind='ATTACHMENT' AND c.level='PARENT' ORDER BY v.id", eligible_values):
                    identity = (row['version_id'], row['chunk_id'])
                    if identity not in seen_parents:
                        seen_parents.add(identity)
                        rows.append(dict(row) | {
                            'retrieval_scores': {}, 'retrieval_ranks': {},
                            'expanded_from_article': False,
                        })
            if navigation:
                # Once an article was retrieved, inspect its active parents before
                # applying the article budget. The answer link can be in another
                # section than the CHILD that matched the question.
                for version_id, (scores, ranks) in candidate_versions.items():
                    for row in db.execute(source_sql + " AND c.version_id=? AND c.level='PARENT' ORDER BY c.ordinal", [*eligible_values, version_id]):
                        identity = (row['version_id'], row['chunk_id'])
                        if identity not in seen_parents:
                            seen_parents.add(identity)
                            rows.append(dict(row) | {'retrieval_scores': scores, 'retrieval_ranks': ranks,
                                                     'expanded_from_article': True})
        # Compare grounded link context before choosing one parent per article.
        # A parent full of scholarship URLs must not win merely by having links.
        from app.services.knowledge_metadata import metadata_for_chunk
        origin_urls = {}
        selected_rows = []
        with self.store.read_connection() as db:
            for rank, row in enumerate(rows, 1):
                if form and row['kind'] == 'ATTACHMENT':
                    # The same title/label matcher already excludes these files below.
                    # Read labels in the source query before hydrating unrelated metadata.
                    row['metadata'] = {'reviewed_source': json.loads(row['reviewed_source_json'])
                                       if row['reviewed_source_json'] else {}}
                    source = row['metadata']['reviewed_source']
                    row['_ranked_form'] = ((row['version_id'], row['chunk_id']) in ranked_parents
                        and attachment_identifiers_match(query, row)
                        and source.get('visual_review_status') == 'PASS'
                        and (source.get('table_preview') or {}).get('preview_kind') in {'FORM', 'FORM_WITH_INSTRUCTIONS'})
                    if not attachment_reference_score(query, row) and not row['_ranked_form']:
                        continue
                row['navigation_links'] = navigation_link_candidates(
                    query, row['excerpt'], title=row['title'], source_url=row['source_url']) if navigation else []
                row['metadata'] = metadata_for_chunk(db, row['version_id'], row['chunk_id'])
                origins = []
                if row['kind'] == 'ATTACHMENT':
                    for article_id in row['metadata']['source_article_ids']:
                        if article_id not in origin_urls:
                            origin = db.execute("""SELECT v.source_url FROM knowledge_document_versions v
                                JOIN knowledge_documents d ON d.id=v.document_id
                                JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id)
                                    FROM knowledge_metadata_revisions WHERE version_id=v.id)
                                WHERE d.kind='ARTICLE' AND v.source_document_id=?
                                AND v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)
                                AND m.verification_status != 'REVOKED' AND m.revoked_at IS NULL
                                AND m.superseded_by_version_id IS NULL""", ('article-' + str(article_id),)).fetchone()
                            origin_urls[article_id] = (origin['source_url'] if origin
                                and official_article_url(origin['source_url']) else None)
                        if origin_urls[article_id]:
                            origins.append(origin_urls[article_id])
                row['metadata']['origin_article_urls'] = list(dict.fromkeys(origins))
                row['_selection_score'] = max((link['relevance_score'] for link in row['navigation_links']), default=0)
                if form and row['kind'] == 'ATTACHMENT':
                    row['_form_match_score'] = attachment_reference_score(query, row)
                    row['_selection_score'] = max(row['_selection_score'], row['_form_match_score'])
                number = str(row['metadata'].get('document_number') or '').split('/', 1)[0]
                if form and number and re.search(r'(?<!\d)' + re.escape(number) + r'(?!\d)', query):
                    row['_selection_score'] += 1
                if preview_requested:
                    row['_selection_score'] += preview_reference_score(query, row)
                    preview = (row['metadata'].get('reviewed_source') or {}).get('table_preview') or {}
                    if 'huong dan' in _fold(query) and preview.get('preview_kind') == 'PROCEDURE':
                        row['_selection_score'] += 1
                row['_document_list_score'] = document_list_score(row['excerpt']) if document_list else 0
                if document_list and (row['metadata'].get('reviewed_source') or {}).get('table_preview'):
                    row['_document_list_score'] = max(1, row['_document_list_score'])
                row['_candidate_rank'] = rank
                selected_rows.append(row)
        rows = [row for row in selected_rows if trusted_source_reference(row) and source_scope_matches_query(query, row)
                and not (form and row['kind'] == 'ATTACHMENT'
                         and not (row.get('_form_match_score') or row.get('_ranked_form')))]
        if document_list and any(row['_document_list_score'] for row in rows):
            rows = [row for row in rows if row['_document_list_score']]
            rows.sort(key=lambda row: row['_candidate_rank'])
        elif navigation:
            rows.sort(key=lambda row: (-row['_selection_score'], row['_candidate_rank']))
            if any(row['_selection_score'] > 0 for row in rows):
                rows = [row for row in rows if row['_selection_score'] > 0 or (form and row.get('_ranked_form'))]
        candidate_parent_count = len(rows)
        if search_intent == 'CONTENT':
            rows = self._expand_source_lists(rows, query, top_k, eligible_sql, eligible_values)
        results, seen = [], set()
        for row in rows:
            preview = (row['metadata'].get('reviewed_source') or {}).get('table_preview')
            # Content questions and explicit sources need distinct sections.
            identity = ((row['version_id'], row['chunk_id']) if source_urls or not navigation else
                        (row['source_url'], preview.get('table_id') if preview else None))
            if not trusted_source_reference(row) or identity in seen:
                continue
            # Never cut a negation, table row or URL to fit the response budget.
            if not row['excerpt'] or len(row['excerpt']) > 12000:
                continue
            seen.add(identity)
            item = {key: row[key] for key in (
                'version_id', 'title', 'source_url', 'published_at', 'chunk_id', 'excerpt', 'section', 'page')}
            links = []
            for link in source_links(row['excerpt']):
                target = link['url']
                try:
                    parsed = urlsplit(target)
                    if (not parsed.hostname or parsed.username or parsed.password
                            or parsed.port not in {None, 80, 443}):
                        continue
                except ValueError:
                    continue
                if target not in links and target != row['source_url']:
                    links.append(target)
            item['embedded_urls'] = links
            item['navigation_links'] = row['navigation_links']
            item['retrieval_scores'] = row['retrieval_scores']
            item['metadata'] = row['metadata']
            item['metadata']['retrieval_selection'] = {
                'strategy': 'grounded-link-context' if navigation else 'ranked-source',
                'search_intent': search_intent,
                'candidate_parents': candidate_parent_count, 'candidate_rank': row['_candidate_rank'],
                'link_relevance': row['_selection_score'], 'article_budget': top_k,
                'expanded_from_article': row['expanded_from_article'],
                'retrieval_ranks': row['retrieval_ranks'],
            }
            if (form and row['kind'] == 'ATTACHMENT' and preview
                    and preview.get('preview_kind') in {'FORM', 'FORM_WITH_INSTRUCTIONS'}):
                item['metadata']['retrieval_selection']['strategy'] = 'ranked-form-candidate'
            if row.get('semantic_parent_chunk_id'):
                item['metadata']['retrieval_selection']['semantic_parent_chunk_id'] = row['semantic_parent_chunk_id']
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def _expand_source_lists(self, rows, query, top_k, eligible_sql, eligible_values):
        """Add a complete source-validated list, within the existing source budget."""
        from app.core.config import get_settings
        from app.services.knowledge_hierarchy import source_list_children
        from app.services.knowledge_metadata import metadata_for_chunk
        from app.services.knowledge_navigation import source_scope_matches_query, trusted_source_reference
        root = (get_settings().knowledge_rag_path.parent / 'artifacts').resolve()
        results, seen, versions = [], set(), {}
        with self.store.read_connection() as db:
            for row in rows:
                identity = (row['version_id'], row['chunk_id'])
                if identity in seen or not row['excerpt'] or len(row['excerpt']) > 12000:
                    continue
                group = [row]
                metadata = row['metadata']
                source = metadata.get('reviewed_source') or {}
                if (metadata.get('kind') == 'ARTICLE' and len(source.get('own_line_refs', [])) == 1
                        and metadata.get('original_artifact_path') and not source.get('table_preview')):
                    try:
                        path = (root.parent / metadata['original_artifact_path']).resolve()
                        if path.parent != root or path.suffix != '.json' or path.stem != metadata.get('source_checksum'):
                            raise ValueError('Not a checksum-addressed article archive')
                        with path.open('rb') as artifact:
                            archive = artifact.read(2_000_001)
                        if len(archive) > 2_000_000:
                            raise ValueError('Article archive exceeds expansion budget')
                        if row['version_id'] not in versions:
                            records = db.execute("""SELECT c.id chunk_id,c.version_id,c.text excerpt,
                                c.section,c.page_start page,r.source_json
                                FROM knowledge_chunks c JOIN knowledge_reviewed_chunks r ON r.chunk_id=c.id
                                JOIN knowledge_document_versions v ON v.id=c.version_id
                                JOIN knowledge_documents d ON d.id=v.document_id
                                JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id)
                                    FROM knowledge_metadata_revisions WHERE version_id=v.id)
                                WHERE c.version_id=? AND c.level='PARENT' AND """ + eligible_sql +
                                ' AND ' + self.store.active_chunk_sql(db, 'c') + ' ORDER BY c.ordinal LIMIT 257',
                                [row['version_id'], *eligible_values]).fetchall()
                            versions[row['version_id']] = [dict(r) | {
                                'reviewed_source':json.loads(r['source_json']),
                                'source_checksum':metadata.get('source_checksum')} for r in records] if len(records) <= 256 else []
                        nodes = versions[row['version_id']]
                        parent = next((n for n in nodes if n['chunk_id'] == row['chunk_id']
                                       and n['excerpt'] == row['excerpt'] and n['reviewed_source'] == source), None)
                        children = source_list_children(parent, nodes, archive) if parent else []
                        if (children and len(results) + len(children) + 1 <= top_k
                                and sum(len(r['excerpt']) for r in [*results, row, *children]) <= 6000):
                            expanded = []
                            for child in children:
                                item = row | {k:child[k] for k in ('chunk_id','version_id','excerpt','section','page')}
                                item.update(metadata=metadata_for_chunk(db,child['version_id'],child['chunk_id']),
                                    retrieval_scores={}, retrieval_ranks={}, navigation_links=[],
                                    semantic_parent_chunk_id=row['chunk_id'])
                                if not trusted_source_reference(item) or not source_scope_matches_query(query,item):
                                    expanded = []
                                    break
                                expanded.append(item)
                            group.extend(expanded)
                    except (OSError, KeyError, TypeError, ValueError):
                        pass  # Unclear provenance keeps the original ranked selection.
                for item in group:
                    identity = (item['version_id'],item['chunk_id'])
                    if identity not in seen:
                        results.append(item)
                        seen.add(identity)
                if len(results) >= top_k:
                    break
        return results

    def _eligible(self, *, document_types: list[str] | None = None, program: str | None = None, cohort: str | None = None,
                  effective_on: str | None = None, review: bool = False, include_attachments: bool = False,
                  source_urls: list[str] | None = None) -> tuple[str, list[Any]]:
        day = date.fromisoformat(effective_on).isoformat() if effective_on else date.today().isoformat()
        source_sql, source_values = self._source_sql(source_urls)
        if review:
            # Unknown metadata remains unknown; known contradictions are excluded.
            # This internal mode is source discovery, never policy eligibility.
            clauses = ["m.verification_status='NEEDS_REVIEW'",
                       "v.conversion_status='EXTRACTED'",
                       "m.revoked_at IS NULL", "m.superseded_by_version_id IS NULL",
                       "v.id=(SELECT MAX(id) FROM knowledge_document_versions WHERE document_id=v.document_id)",
                       ("EXISTS (SELECT 1 FROM knowledge_documents d WHERE d.id=v.document_id AND d.kind IN ('ARTICLE','ATTACHMENT'))"
                        if include_attachments else "EXISTS (SELECT 1 FROM knowledge_documents d WHERE d.id=v.document_id AND d.kind='ARTICLE')"),
                       "(m.effective_from IS NULL OR m.effective_from<=?)",
                       "(m.effective_to IS NULL OR m.effective_to>=?)"]
            params: list[Any] = [day, day]
            for field, value in (('program', program), ('cohort', cohort)):
                if value is not None:
                    clauses.append(f"(m.{field} IS NULL OR m.{field}=?)")
                    params.append(value)
            if document_types:
                clauses.append("(m.document_type IS NULL OR m.document_type IN (" + ','.join('?' * len(document_types)) + '))')
                params.extend(document_types)
            return ' AND '.join(clauses) + source_sql, [*params, *source_values]
        scope, values = _scope_sql(program, cohort)
        types = "" if not document_types else " AND m.document_type IN (" + ",".join("?" * len(document_types)) + ")"
        return ("m.verification_status='VERIFIED' AND m.effective_from<=? AND "
                "(m.effective_to IS NULL OR m.effective_to>=?) AND "
                "(m.revoked_at IS NULL OR m.revoked_at>?) AND m.superseded_by_version_id IS NULL AND " + scope + types + source_sql,
                [day, day, day, *values, *(document_types or []), *source_values])

    def lexical(self, query: str, *, document_types: list[str] | None = None, program: str | None = None,
                cohort: str | None = None, effective_on: str | None = None, top_k: int = 8,
                review: bool = False, source_urls: list[str] | None = None) -> list[dict[str, Any]]:
        where, values = self._eligible(document_types=document_types, program=program, cohort=cohort,
                                      effective_on=effective_on, review=review, include_attachments=True,
                                      source_urls=source_urls)
        sql = """SELECT c.id chunk_id, c.parent_chunk_id, c.text excerpt, c.section, c.page_start, c.page_end,
                 v.id version_id, v.title, v.source_url, m.document_type, m.form_url, bm25(knowledge_chunks_fts) rank
                 FROM knowledge_chunks_fts JOIN knowledge_chunks c ON c.id=knowledge_chunks_fts.chunk_id
                 JOIN knowledge_document_versions v ON v.id=c.version_id
                 JOIN knowledge_metadata_revisions m ON m.id=(SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1)
                 WHERE knowledge_chunks_fts MATCH ? AND c.level='CHILD' AND """ + where
        match = _match_query(query)
        if self.store.dialect == "postgresql":
            match = match.replace('"', '').replace(" OR ", " ")
            sql = """WITH corpus AS (
                SELECT count(*) total,avg(document_length) average_length FROM knowledge_chunks_fts
            ), query_terms AS (
                SELECT unnest(tsvector_to_array(to_tsvector('hnue_simple',?))) word
            ), query_match AS (
                SELECT to_tsquery('hnue_simple',string_agg(quote_literal(word),' | ')) query FROM query_terms
            ) SELECT c.id chunk_id,c.parent_chunk_id,c.text excerpt,c.section,c.page_start,c.page_end,
                v.id version_id,v.title,v.source_url,m.document_type,m.form_url,-scores.score rank
                FROM knowledge_chunks_fts f JOIN knowledge_chunks c ON c.id=f.chunk_id
                JOIN knowledge_document_versions v ON v.id=c.version_id
                JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id) FROM knowledge_metadata_revisions WHERE version_id=v.id)
                CROSS JOIN corpus CROSS JOIN query_match
                JOIN LATERAL (
                    SELECT sum(greatest(ln((corpus.total-stats.documents+0.5)/(stats.documents+0.5)),0.000001)
                        *cardinality(tokens.positions)*2.2/
                        (cardinality(tokens.positions)+1.2*(0.25+0.75*f.document_length/corpus.average_length))) score
                    FROM unnest(f.search_terms) tokens
                    JOIN query_terms q ON q.word=tokens.lexeme
                    JOIN knowledge_lexical_terms stats ON stats.word=q.word
                ) scores ON scores.score IS NOT NULL
                WHERE f.search_terms @@ query_match.query AND c.level='CHILD' AND """ + where
        with self.store.read_connection() as db:
            sql = sql.replace("v.id version_id,", self.store.retrieval_text_sql(db) + " retrieval_text, v.id version_id,")
            sql += " AND " + self.store.active_chunk_sql(db) + " ORDER BY rank LIMIT ?"
            return [dict(row) | {"bm25": -float(row["rank"])} for row in db.execute(sql, [match, *values, top_k])]

    def index_vectors(self, embedder: Embedder) -> int:
        with self.store.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS knowledge_chunk_vectors (chunk_id TEXT NOT NULL REFERENCES knowledge_chunks(id), model_id TEXT NOT NULL, dimensions INTEGER NOT NULL, vector_json TEXT NOT NULL, PRIMARY KEY(chunk_id, model_id))")
            chunks = db.execute("SELECT c.id," + self.store.retrieval_text_sql(db) +
                                " text FROM knowledge_chunks c WHERE c.level='CHILD' AND " +
                                self.store.active_chunk_sql(db) + " ORDER BY c.id").fetchall()
            vectors = embedder.encode([row["text"] for row in chunks])
            if len(vectors) != len(chunks):
                raise ValueError("Embedding adapter trả vector không hợp lệ")
            vectors = [_finite_nonzero_vector(vector, "Embedding adapter trả vector không hợp lệ") for vector in vectors]
            dimensions = len(vectors[0]) if vectors else 0
            if any(len(vector) != dimensions for vector in vectors):
                raise ValueError("Embedding adapter trả vector khác số chiều")
            for row, vector in zip(chunks, vectors):
                db.execute("""INSERT INTO knowledge_chunk_vectors (chunk_id,model_id,dimensions,vector_json)
                    VALUES (?, ?, ?, ?) ON CONFLICT (chunk_id,model_id) DO UPDATE
                    SET dimensions=excluded.dimensions,vector_json=excluded.vector_json""",
                    (row["id"], embedder.model_id, dimensions, json.dumps(vector)))
            return len(chunks)

    def vector(self, query: str, embedder: Embedder, **filters) -> list[dict[str, Any]]:
        # Filter candidates before ranking so an inapplicable top vector cannot hide a scoped document.
        top_k = filters.pop("top_k", 8)
        where, values = self._eligible(include_attachments=True, **filters)
        with self.store.read_connection() as db:
            where += " AND " + self.store.active_chunk_sql(db)
            eligible_chunks = db.execute(
                """SELECT COUNT(*) FROM knowledge_chunks c
                   JOIN knowledge_document_versions v ON v.id=c.version_id
                   JOIN knowledge_metadata_revisions m ON m.id=(
                       SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1
                   ) WHERE c.level='CHILD' AND """ + where,
                values,
            ).fetchone()[0]
            has_vector_table = table_exists(db, "knowledge_chunk_vectors")
            if not has_vector_table:
                if eligible_chunks:
                    raise VectorIndexUnavailable(f"Chưa có vector index cho embedding model {embedder.model_id}")
                return []
            indexed_chunks = db.execute(
                """SELECT COUNT(*) FROM knowledge_chunk_vectors x
                   JOIN knowledge_chunks c ON c.id=x.chunk_id
                   JOIN knowledge_document_versions v ON v.id=c.version_id
                   JOIN knowledge_metadata_revisions m ON m.id=(
                       SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1
                   ) WHERE x.model_id=? AND c.level='CHILD' AND """ + where,
                [embedder.model_id, *values],
            ).fetchone()[0]
            if eligible_chunks != indexed_chunks:
                raise VectorIndexUnavailable(f"Vector index cho embedding model {embedder.model_id} chưa đầy đủ")
            if self.store.dialect == "postgresql":
                if not eligible_chunks:
                    return []
                query_vectors = embedder.encode([query])
                if len(query_vectors) != 1:
                    raise ValueError("Embedding query không hợp lệ")
                needle = _finite_nonzero_vector(query_vectors[0], "Embedding query không hợp lệ")
                dimensions = db.execute("""SELECT DISTINCT x.dimensions FROM knowledge_chunk_vectors x
                    JOIN knowledge_chunks c ON c.id=x.chunk_id
                    JOIN knowledge_document_versions v ON v.id=c.version_id
                    JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id) FROM knowledge_metadata_revisions WHERE version_id=v.id)
                    WHERE x.model_id=? AND c.level='CHILD' AND """ + where,
                    [embedder.model_id, *values]).fetchall()
                if any(row[0] != len(needle) for row in dimensions):
                    raise ValueError("Embedding query không khớp số chiều của vector index")
                vector = json.dumps(needle)
                sql = """SELECT c.id chunk_id,c.parent_chunk_id,c.text excerpt,c.section,c.page_start,c.page_end,
                    """ + self.store.retrieval_text_sql(db) + """ retrieval_text,
                    v.id version_id,v.title,v.source_url,m.document_type,m.form_url,x.dimensions,
                    1-(x.embedding <=> CAST(? AS vector)) AS vector
                    FROM knowledge_chunk_vectors x JOIN knowledge_chunks c ON c.id=x.chunk_id
                    JOIN knowledge_document_versions v ON v.id=c.version_id
                    JOIN knowledge_metadata_revisions m ON m.id=(SELECT MAX(id) FROM knowledge_metadata_revisions WHERE version_id=v.id)
                    WHERE x.model_id=? AND c.level='CHILD' AND """ + where + " ORDER BY x.embedding <=> CAST(? AS vector),c.id LIMIT ?"
                return [dict(row) for row in db.execute(sql, [vector, embedder.model_id, *values, vector, top_k])]
            rows = list(db.execute("""SELECT c.id chunk_id,c.parent_chunk_id,c.text excerpt,c.section,c.page_start,c.page_end,
                """ + self.store.retrieval_text_sql(db) + """ retrieval_text,
                v.id version_id,v.title,v.source_url,m.document_type,m.form_url,x.dimensions,x.vector_json FROM knowledge_chunk_vectors x
                JOIN knowledge_chunks c ON c.id=x.chunk_id JOIN knowledge_document_versions v ON v.id=c.version_id
                JOIN knowledge_metadata_revisions m ON m.id=(SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1)
                WHERE x.model_id=? AND c.level='CHILD' AND """ + where, [embedder.model_id, *values]))
        if not rows:
            return []
        query_vectors = embedder.encode([query])
        if len(query_vectors) != 1:
            raise ValueError("Embedding query không hợp lệ")
        needle = _finite_nonzero_vector(query_vectors[0], "Embedding query không hợp lệ")
        parsed_vectors: dict[str, list[float]] = {}
        for row in rows:
            try:
                stored = _finite_nonzero_vector(json.loads(row["vector_json"]), "Vector index không hợp lệ")
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Vector index không hợp lệ") from exc
            if len(stored) != row["dimensions"] or len(stored) != len(needle):
                raise ValueError("Embedding query không khớp số chiều của vector index")
            parsed_vectors[row["chunk_id"]] = stored
        def cosine(row):
            vector = parsed_vectors[row["chunk_id"]]
            return sum(a*b for a, b in zip(needle, vector)) / max(1e-12, math.sqrt(sum(a*a for a in needle))*math.sqrt(sum(b*b for b in vector)))
        return [dict(row) | {"vector": cosine(row)} for row in sorted(rows, key=cosine, reverse=True)[:top_k]]

    def hybrid(self, query: str, embedder: Embedder | None = None, reranker: LocalCrossEncoder | None = None,
               *, reranker_top_k: int | None = None, search_intent: SearchIntent = 'CONTENT', **filters) -> list[dict[str, Any]]:
        candidate_k = max(filters.get("top_k", 8) * 4, 20)
        branch_filters = dict(filters, top_k=candidate_k)
        lexical = self.lexical(query, **branch_filters)
        vectors = self.vector(query, embedder, **branch_filters) if embedder else []
        merged: dict[str, dict[str, Any]] = {}
        for rank, row in enumerate(lexical, 1): merged[row["chunk_id"]] = dict(row, rrf=1/(60+rank))
        for rank, row in enumerate(vectors, 1):
            current = merged.setdefault(row["chunk_id"], dict(row))
            current.update(row)
            current["rrf"] = current.get("rrf", 0) + 1/(60+rank)
        result = sorted(merged.values(), key=lambda row: row["rrf"], reverse=True)
        rrf_order = list(result)
        for rank, row in enumerate(rrf_order, 1):
            row['rrf_rank'] = rank
        if reranker and result:
            pool = result[:candidate_k if reranker_top_k is None else max(1, min(candidate_k, reranker_top_k))]
            # The dense index may use a compact own-clause input. The cross
            # encoder needs the prose's stored conditions and ancestor context.
            # Image/table/form inputs keep their reviewed labels, not raw cells.
            prose = set()
            with self.store.read_connection() as db:
                if table_exists(db, 'knowledge_chunk_metadata'):
                    reviewed_source = ("(SELECT source_json FROM knowledge_reviewed_chunks WHERE chunk_id=c.id)"
                                       if table_exists(db, 'knowledge_reviewed_chunks') else "NULL")
                    prose = {(row['id'], row['version_id']) for row in db.execute(
                        "SELECT c.id,c.version_id," + reviewed_source + " reviewed_source_json FROM knowledge_chunks c "
                        "JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id "
                        "WHERE a.content_kind='source_prose' AND c.id IN ("
                        + ','.join('?' for _ in pool) + ')', [row['chunk_id'] for row in pool])
                        # Some imports repeat all document footnotes in every
                        # child; keep the existing input until their scope is resolved.
                        if not json.loads(row['reviewed_source_json'] or '{}').get('footnotes')}
            for row in pool:
                row['reranker_text'] = (row['excerpt'] if (row['chunk_id'], row.get('version_id')) in prose
                                        else row.get('retrieval_text', row['excerpt']))
            scores = reranker.score(query, [row['reranker_text'] for row in pool])
            if len(scores) != len(pool) or not all(math.isfinite(score) for score in scores):
                raise ValueError("Reranker trả score không hợp lệ")
            for row, score in zip(pool, scores): row["reranker"] = score
            result = sorted(pool, key=lambda row: row["reranker"], reverse=True)
            for rank, row in enumerate(result, 1):
                row['reranker_rank'] = rank
            if filters.get('review') and search_intent in {'FORM', 'LINK', 'PREVIEW'}:
                # Preserve the strongest retrieval candidates when a short
                # endpoint article gets a low reranker score. Selection still
                # requires exact link context from the stored source.
                budget = filters.get('top_k', 8)
                reserved = rrf_order[:max(1, budget // 2)]
                reserved_ids = {row['chunk_id'] for row in reserved}
                result = reserved + [row for row in result if row['chunk_id'] not in reserved_ids]
        result = result[:filters.get("top_k", 8)]
        with self.store.read_connection() as db:
            for row in result:
                parent = db.execute("SELECT text FROM knowledge_chunks WHERE id=?", (row["parent_chunk_id"],)).fetchone()
                row["parent_context"] = parent[0] if parent else row["excerpt"]
        return result
