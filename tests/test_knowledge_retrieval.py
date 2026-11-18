from pathlib import Path
import os
import sqlite3

import pytest

from app.services.knowledge_retrieval import HybridRetriever, LocalCrossEncoder, LocalSentenceTransformer, VectorIndexUnavailable
from app.services.knowledge_store import KnowledgeStore


class FakeEmbedder:
    model_id = "fake@checksum"
    def encode(self, texts):
        return [[1.0, float("học bổng" in text.lower())] for text in texts]


def ready(tmp_path: Path) -> KnowledgeStore:
    legacy = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(legacy)
    db.execute("""CREATE TABLE documents (id TEXT PRIMARY KEY,kind TEXT,title TEXT,category TEXT,source_url TEXT,article_ids TEXT,published_at TEXT,effective_from TEXT,verification_status TEXT,conversion_status TEXT,markdown TEXT,markdown_path TEXT,original_path TEXT,checksum TEXT,warnings TEXT,imported_at TEXT)""")
    db.execute("INSERT INTO documents VALUES ('a','ATTACHMENT','Học bổng','', 'https://hnue.edu.vn/a.pdf','[]',NULL,NULL,'NEEDS_REVIEW','EXTRACTED','# Điều 1\n\n## Trang 2\n\nHọc bổng hỗ trợ sinh viên',NULL,NULL,'a','', '')")
    db.commit(); db.close()
    store = KnowledgeStore(tmp_path / "rag.sqlite3"); store.import_legacy_archive(legacy)
    store.review_metadata(1, verification_status="VERIFIED", document_type="POLICY", scope="GLOBAL", effective_from="2020-01-01", note="checked", actor="admin")
    store.rebuild_chunks(1, child_chars=200, overlap=20)
    return store


def test_lexical_vector_hybrid_and_parent_context(tmp_path):
    retriever = HybridRetriever(ready(tmp_path)); fake = FakeEmbedder()
    assert retriever.lexical("học bổng")[0]["page_start"] == 2
    assert retriever.index_vectors(fake) > 0
    rows = retriever.hybrid("học bổng", fake)
    assert rows[0]["bm25"] > 0 and rows[0]["vector"] > 0 and "Trang 2" in rows[0]["parent_context"]


def test_vector_rejects_dimension_mismatch_and_malformed_query(tmp_path):
    retriever = HybridRetriever(ready(tmp_path)); fake = FakeEmbedder(); retriever.index_vectors(fake)
    class Bad(FakeEmbedder):
        model_id = fake.model_id
        def encode(self, texts): return [[1.0, 2.0, 3.0] for _ in texts]
    with pytest.raises(ValueError, match="số chiều"):
        retriever.vector("học bổng", Bad())
    with pytest.raises(ValueError):
        retriever.lexical("!!!")


def test_vector_reports_requested_model_index_is_unavailable_but_empty_scope_is_normal(tmp_path):
    retriever = HybridRetriever(ready(tmp_path)); fake = FakeEmbedder()
    with pytest.raises(VectorIndexUnavailable, match="Chưa có vector index"):
        retriever.vector("học bổng", fake)
    # An eligible-scope absence is not an index failure.
    assert retriever.vector("học bổng", fake, document_types=["FORM"]) == []


def test_verified_effective_scope_filter_precedes_limit_and_excludes_revoked(tmp_path):
    store = ready(tmp_path); retriever = HybridRetriever(store)
    store.review_metadata(1, verification_status="REVOKED", document_type="POLICY", scope="GLOBAL", effective_from="2020-01-01", revoked_at="2021-01-01", note="old", actor="admin")
    assert retriever.lexical("học bổng", effective_on="2022-01-01") == []


def scoped_store(tmp_path: Path) -> KnowledgeStore:
    legacy = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(legacy)
    db.execute("""CREATE TABLE documents (id TEXT PRIMARY KEY,kind TEXT,title TEXT,category TEXT,source_url TEXT,article_ids TEXT,published_at TEXT,effective_from TEXT,verification_status TEXT,conversion_status TEXT,markdown TEXT,markdown_path TEXT,original_path TEXT,checksum TEXT,warnings TEXT,imported_at TEXT)""")
    names = ["global", "program", "cohort", "future", "unverified", "revoked", "superseded"]
    for name in names:
        db.execute("INSERT INTO documents VALUES (?, 'ATTACHMENT', ?, '', ?, '[]', NULL, NULL, 'NEEDS_REVIEW', 'EXTRACTED', ?, NULL, NULL, ?, '', '')", (
            name, name, f"https://hnue.edu.vn/{name}.pdf", f"needle {name}", name,
        ))
    db.commit(); db.close()
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)
    versions = {row["title"]: row["id"] for row in _versions(store)}
    def review(title, **kwargs):
        metadata = {"scope": "GLOBAL", "effective_from": "2020-01-01"} | kwargs
        return store.review_metadata(
            versions[title], verification_status="VERIFIED", document_type="POLICY",
            note="reviewed", actor="admin", **metadata,
        )
    review("global", scope="GLOBAL")
    review("program", scope="PROGRAM", program="CNTT")
    review("cohort", scope="PROGRAM_COHORT", program="CNTT", cohort="K70")
    review("future", scope="GLOBAL", effective_from="2030-01-01")
    review("revoked", scope="GLOBAL", revoked_at="2021-01-01")
    review("superseded", scope="GLOBAL", superseded_by_version_id=versions["global"])
    store.rebuild_chunks(versions["global"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["program"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["cohort"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["future"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["unverified"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["revoked"], child_chars=200, overlap=20)
    store.rebuild_chunks(versions["superseded"], child_chars=200, overlap=20)
    return store


def _versions(store: KnowledgeStore):
    with store.read_connection() as db:
        return db.execute("SELECT id, title FROM knowledge_document_versions").fetchall()


def test_filters_are_applied_before_limit_for_default_program_cohort_date_and_statuses(tmp_path):
    retriever = HybridRetriever(scoped_store(tmp_path))

    # The five ineligible records are indexed and lexically identical, so a
    # filter applied after LIMIT 1 would be able to hide the global result.
    assert [row["title"] for row in retriever.lexical("needle", top_k=1, effective_on="2026-01-01")] == ["global"]
    assert {row["title"] for row in retriever.lexical("needle", program="CNTT", effective_on="2026-01-01")} == {"global", "program"}
    assert {row["title"] for row in retriever.lexical("needle", program="CNTT", cohort="K70", effective_on="2026-01-01")} == {"global", "program", "cohort"}
    assert "future" not in {row["title"] for row in retriever.lexical("needle", effective_on="2029-12-31")}
    assert "future" in {row["title"] for row in retriever.lexical("needle", effective_on="2030-01-01")}


def test_vector_uses_the_same_default_eligibility_filters_before_ranking(tmp_path):
    retriever = HybridRetriever(scoped_store(tmp_path)); fake = FakeEmbedder()
    retriever.index_vectors(fake)

    assert [row["title"] for row in retriever.vector("needle", fake, top_k=1, effective_on="2026-01-01")] == ["global"]


def test_model_fingerprint_ignores_cache_readme_and_locks_but_not_replaced_weights(tmp_path):
    model = tmp_path / "embedding"; model.mkdir()
    (model / "config.json").write_text('{"hidden_size": 2}')
    weights = model / "model.safetensors"; weights.write_bytes(b"aaaa")
    (model / "README.md").write_text("documentation one")
    (model / ".cache").mkdir(); (model / ".cache" / "download.lock").write_text("one")
    (model / "download.incomplete").write_text("partial")
    first = LocalSentenceTransformer(model, model_id="embedding", max_tokens=128).model_id

    (model / "README.md").write_text("documentation two")
    (model / ".cache" / "download.lock").write_text("two")
    assert LocalSentenceTransformer(model, model_id="embedding", max_tokens=128).model_id == first

    original_stat = weights.stat()
    weights.write_bytes(b"bbbb")  # Same size, and preserve mtime to catch unsafe stat caches.
    os.utime(weights, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    changed = LocalSentenceTransformer(model, model_id="embedding", max_tokens=128).model_id
    assert changed != first
    assert "source-token-weighted-window-mean-v2" in changed and "max_tokens=128" in changed


class _WindowTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        assert pair is False
        return 2

    @staticmethod
    def _ids(text):
        return [int(token[1:]) for token in text.split() if token]

    def __call__(self, texts, *, add_special_tokens, truncation, return_offsets_mapping=False, verbose=False):
        assert truncation is False
        assert verbose is False
        rows = []
        offsets = []
        for text in texts:
            ids = self._ids(text)
            rows.append(([101] + ids + [102]) if add_special_tokens else ids)
            cursor = 0; row_offsets = []
            for token in text.split():
                start = text.index(token, cursor); cursor = start + len(token)
                row_offsets.append((start, cursor))
            offsets.append(row_offsets)
        result = {"input_ids": rows}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        return " ".join(f"t{value}" for value in ids if value not in {101, 102})


class _WindowModel:
    max_seq_length = 5
    tokenizer = _WindowTokenizer()

    def __init__(self):
        self.seen = []

    def encode(self, texts, *, normalize_embeddings, convert_to_numpy):
        assert normalize_embeddings and convert_to_numpy
        self.seen.extend(texts)
        return [[float(sum(_WindowTokenizer._ids(text)) or 1), 1.0] for text in texts]


def test_embedding_windows_cover_trailing_tokens_without_model_truncation(tmp_path):
    model_dir = tmp_path / "embedding"; model_dir.mkdir(); (model_dir / "config.json").write_text("{}")
    adapter = LocalSentenceTransformer(model_dir, max_tokens=5)
    fake_model = _WindowModel(); adapter._model = fake_model

    vector = adapter.encode(["t1 t2 t3 t4 t5 t6 t7 t8 t9"])[0]

    assert fake_model.seen == ["t1 t2 t3", " t4 t5 t6", " t7 t8 t9"]
    assert "".join(fake_model.seen) == "t1 t2 t3 t4 t5 t6 t7 t8 t9"
    assert all(len(_WindowTokenizer._ids(window)) + 2 <= fake_model.max_seq_length for window in fake_model.seen)
    assert len(vector) == 2 and all(value == value and abs(value) <= 1 for value in vector)


class _BoundaryTokenizer:
    """Simulates a normalizing subword tokenizer at a window boundary."""
    def num_special_tokens_to_add(self, pair=False): return 2

    def __call__(self, texts, *, add_special_tokens, truncation, return_offsets_mapping=False, verbose=False):
        assert truncation is False and verbose is False
        ids, mappings = [], []
        for text in texts:
            # The full source has three subword IDs, but each source slice is
            # normalized to a different ID sequence.  Exact ID round-tripping
            # would falsely reject the first window.
            raw = {"abcdef": [1, 2, 3], "abcd": [9], "ef": [8]}.get(text, [7] if text else [])
            ids.append(([101] + raw + [102]) if add_special_tokens else raw)
            mappings.append([(0, 2), (2, 4), (4, 6)] if text == "abcdef" else [(0, len(text))] if text else [])
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = mappings
        return result

    @staticmethod
    def decode(ids, skip_special_tokens=True): return ""


def test_embedding_windows_keep_source_text_when_subword_ids_do_not_round_trip(tmp_path):
    model_dir = tmp_path / "embedding"; model_dir.mkdir(); (model_dir / "config.json").write_text("{}")
    adapter = LocalSentenceTransformer(model_dir, max_tokens=4)
    class Model:
        max_seq_length = 4
        tokenizer = _BoundaryTokenizer()
        def __init__(self): self.seen = []
        def encode(self, texts, *, normalize_embeddings, convert_to_numpy):
            self.seen.extend(texts)
            return [[1.0, 1.0] for _ in texts]
    fake_model = Model(); adapter._model = fake_model

    adapter.encode(["abcdef"])

    assert "".join(fake_model.seen) == "abcdef"
    assert fake_model.seen == ["abcd", "ef"]


def test_rrf_uses_expanded_branch_candidates_and_reranker_validates_scores(tmp_path, monkeypatch):
    retriever = HybridRetriever(ready(tmp_path))
    def row(name):
        return {"chunk_id": name, "parent_chunk_id": None, "excerpt": name, "title": name}
    monkeypatch.setattr(retriever, "lexical", lambda query, **filters: [row("a"), row("b"), row("c")])
    monkeypatch.setattr(retriever, "vector", lambda query, embedder, **filters: [row("b"), row("c"), row("a")])

    # b is rank 2 then 1, so it beats a (rank 1 then 3) by RRF.
    assert retriever.hybrid("needle", embedder=object(), top_k=1)[0]["chunk_id"] == "b"

    class Reranker:
        def score(self, query, texts):
            return [99.0 if text == "c" else 0.0 for text in texts]
    # c begins outside the final top-1 but remains in the expanded rerank pool.
    assert retriever.hybrid("needle", embedder=object(), reranker=Reranker(), top_k=1)[0]["chunk_id"] == "c"

    class BadReranker:
        def score(self, query, texts):
            return [float("nan")] * len(texts)
    with pytest.raises(ValueError, match="Reranker"):
        retriever.hybrid("needle", embedder=object(), reranker=BadReranker(), top_k=1)


def test_local_cross_encoder_rejects_nonfinite_or_wrong_length_scores(tmp_path):
    model_dir = tmp_path / "reranker"; model_dir.mkdir(); (model_dir / "config.json").write_text("{}")
    reranker = LocalCrossEncoder(model_dir)

    class Model:
        def __init__(self, scores): self.scores = scores
        def predict(self, pairs, **kwargs): return self.scores

    reranker._model = Model([0.1, 0.2])
    assert reranker.score("q", ["a", "b"]) == [0.1, 0.2]
    reranker._model = Model([float("nan")])
    with pytest.raises(ValueError, match="Reranker"):
        reranker.score("q", ["a", "b"])
