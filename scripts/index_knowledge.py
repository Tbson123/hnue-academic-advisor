"""Build immutable retrieval chunks and an optional local vector index.

This is an operator command.  It imports the local ingestion archive into the
separate RAG archive, creates chunks only for already EXTRACTED versions, and
never changes review metadata.  Supplying an embedding path is optional; no
model is downloaded by this command.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3

from app.services.knowledge_retrieval import HybridRetriever, LocalSentenceTransformer
from app.services.knowledge_store import KnowledgeStore


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build local immutable HNUE RAG chunks and optional vector index")
    parser.add_argument("--root", type=Path, default=Path("data/hnue_knowledge"), help="Directory containing knowledge.sqlite3 and rag.sqlite3")
    parser.add_argument("--strategy", choices=("semantic", "legacy"), default="semantic")
    parser.add_argument("--child-chars", type=int, help="Child character target (semantic: 800; legacy: 360)")
    parser.add_argument("--overlap", type=int, help="Whole-atom overlap budget (semantic: 100; legacy: 48)")
    parser.add_argument("--parent-chars", type=int, default=2400, help="Soft semantic parent target (default: 2400)")
    parser.add_argument("--output", type=Path, help="Build a separate candidate archive from the current RAG archive")
    parser.add_argument("--embedding-model", type=Path, help="Explicit local SentenceTransformer model directory; never downloaded")
    parser.add_argument("--max-tokens", type=int, default=128, help="Maximum embedding sequence tokens (default: 128)")
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    args.child_chars = args.child_chars if args.child_chars is not None else (800 if args.strategy == "semantic" else 360)
    args.overlap = args.overlap if args.overlap is not None else (100 if args.strategy == "semantic" else 48)
    source = args.root / "knowledge.sqlite3"
    if not source.is_file():
        raise SystemExit(f"Không có ingestion archive: {source}")
    if args.child_chars < 200 or not 0 <= args.overlap < args.child_chars:
        raise SystemExit("child-chars phải >= 200 và overlap phải từ 0 đến nhỏ hơn child-chars")
    if args.max_tokens <= 0:
        raise SystemExit("max-tokens phải là số nguyên dương")
    if args.strategy == "semantic" and args.parent_chars < args.child_chars:
        raise SystemExit("parent-chars phải >= child-chars")

    archive = args.root / "rag.sqlite3"
    if args.output:
        if args.output.resolve() == archive.resolve() or args.output.exists():
            raise SystemExit("output phải là đường dẫn mới, khác archive đang dùng")
        if args.output.resolve().parent != archive.resolve().parent:
            raise SystemExit("output phải cùng thư mục archive để giữ đường dẫn artifact bất biến")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if archive.is_file():
            with sqlite3.connect(archive.resolve().as_uri() + "?mode=ro", uri=True) as origin, sqlite3.connect(args.output) as destination:
                origin.backup(destination)
        archive = args.output
    store = KnowledgeStore(archive)
    bridge = store.import_legacy_archive(source, actor="index-knowledge")
    with store.read_connection() as db:
        versions = [row[0] for row in db.execute(
            "SELECT id FROM knowledge_document_versions WHERE conversion_status='EXTRACTED' ORDER BY id"
        )]
    child_chunks = sum(
        (store.build_semantic_chunks(version_id, child_chars=args.child_chars, overlap=args.overlap,
                                     parent_chars=args.parent_chars) if args.strategy == "semantic"
         else store.rebuild_chunks(version_id, child_chars=args.child_chars, overlap=args.overlap))
        for version_id in versions
    )
    result: dict[str, object] = {
        "archive": str(store.path),
        "imported_versions": bridge["imported_versions"],
        "extracted_versions": len(versions),
        "child_chunks": child_chunks,
        "vector_chunks": None,
        "embedding_model_id": None,
        "chunk_strategy": args.strategy,
    }
    if args.embedding_model:
        embedder = LocalSentenceTransformer(
            args.embedding_model, max_tokens=args.max_tokens,
        )
        result["vector_chunks"] = HybridRetriever(store).index_vectors(embedder)
        result["embedding_model_id"] = embedder.model_id
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
