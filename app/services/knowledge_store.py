"""Immutable local document-version store for the HNUE knowledge archive.

This module deliberately uses a database separate from ``advisor.db``.  The
archive importer records what was found; it never promotes a source to
``VERIFIED``.  A local review command appends a metadata revision with an audit
note when an operator has checked a document.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import re
from typing import Any, Iterator
from urllib.parse import urlsplit
from uuid import uuid4


REVIEW_STATUSES = {"NEEDS_REVIEW", "VERIFIED", "REVOKED"}
SCOPES = {"UNKNOWN", "GLOBAL", "PROGRAM", "PROGRAM_COHORT"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def safe_http_url(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("URL phải là http(s) hợp lệ, không có thông tin đăng nhập")
    return value


def iso_date(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError(f"{field} phải có dạng YYYY-MM-DD") from exc


class KnowledgeStoreUnavailable(RuntimeError):
    pass


def table_exists(db, name: str) -> bool:
    if getattr(db, "dialect", "sqlite") == "postgresql":
        return db.has_table(name)
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone())


def json_text_sql(db, column: str, path: str) -> str:
    if getattr(db, "dialect", "sqlite") == "postgresql":
        fields = path.removeprefix('$.').replace('.', ',')
        return f"({column}::jsonb #>> '{{{fields}}}')"
    return f"json_extract({column},'{path}')"


class KnowledgeStore:
    dialect = "sqlite"

    """SQLite access layer for immutable documents and metadata review history."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            self.create_schema(db)
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Open an existing archive without schema writes (safe for read-only mounts)."""
        if not self.path.exists():
            raise FileNotFoundError(f"Chưa có RAG archive: {self.path}")
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def create_schema(db: sqlite3.Connection) -> None:
        db.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS knowledge_ingestion_runs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                source_path TEXT,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                status TEXT NOT NULL,
                imported_count INTEGER NOT NULL DEFAULT 0,
                note TEXT
            );
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                canonical_source_url TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(kind, canonical_source_url)
            );
            CREATE TABLE IF NOT EXISTS knowledge_document_versions (
                id INTEGER PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES knowledge_documents(id),
                source_document_id TEXT,
                title TEXT NOT NULL,
                source_url TEXT NOT NULL,
                source_article_ids TEXT NOT NULL DEFAULT '[]',
                published_at TEXT,
                original_path TEXT,
                markdown_path TEXT,
                markdown TEXT NOT NULL DEFAULT '',
                content_checksum TEXT NOT NULL,
                source_checksum TEXT,
                conversion_status TEXT,
                conversion_warnings TEXT,
                original_artifact_path TEXT,
                imported_at TEXT NOT NULL,
                ingestion_run_id TEXT REFERENCES knowledge_ingestion_runs(id),
                UNIQUE(document_id, content_checksum)
            );
            CREATE TABLE IF NOT EXISTS knowledge_metadata_revisions (
                id INTEGER PRIMARY KEY,
                version_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                verification_status TEXT NOT NULL,
                document_type TEXT,
                scope TEXT NOT NULL DEFAULT 'UNKNOWN',
                program TEXT,
                cohort TEXT,
                effective_from TEXT,
                effective_to TEXT,
                form_url TEXT,
                revoked_at TEXT,
                superseded_by_version_id INTEGER REFERENCES knowledge_document_versions(id),
                note TEXT NOT NULL,
                actor TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_knowledge_versions_document ON knowledge_document_versions(document_id);
            CREATE INDEX IF NOT EXISTS ix_knowledge_metadata_version ON knowledge_metadata_revisions(version_id, id DESC);
            CREATE TABLE IF NOT EXISTS knowledge_links (
                id INTEGER PRIMARY KEY,
                from_version_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                to_url TEXT NOT NULL,
                relation TEXT NOT NULL,
                label TEXT,
                UNIQUE(from_version_id, to_url, relation)
            );
            CREATE TABLE IF NOT EXISTS knowledge_conflicts (
                id INTEGER PRIMARY KEY,
                version_low_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                version_high_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                created_at TEXT NOT NULL,
                CHECK(version_low_id < version_high_id),
                UNIQUE(version_low_id, version_high_id)
            );
            CREATE TABLE IF NOT EXISTS knowledge_conflict_revisions (
                id INTEGER PRIMARY KEY,
                conflict_id INTEGER NOT NULL REFERENCES knowledge_conflicts(id),
                status TEXT NOT NULL CHECK(status IN ('ACTIVE', 'RESOLVED')),
                note TEXT NOT NULL,
                actor TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_knowledge_conflict_revisions_latest
                ON knowledge_conflict_revisions(conflict_id, id DESC);
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id TEXT PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                parent_chunk_id TEXT REFERENCES knowledge_chunks(id), level TEXT NOT NULL,
                ordinal INTEGER NOT NULL, section TEXT, page_start INTEGER, page_end INTEGER,
                text TEXT NOT NULL, UNIQUE(version_id, level, ordinal)
            );
            CREATE INDEX IF NOT EXISTS ix_knowledge_chunks_version ON knowledge_chunks(version_id);
            CREATE TABLE IF NOT EXISTS knowledge_chunk_generations (version_id INTEGER PRIMARY KEY REFERENCES knowledge_document_versions(id), child_chars INTEGER NOT NULL, overlap INTEGER NOT NULL, created_at TEXT NOT NULL);
            CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61 remove_diacritics 2');
            """
        )
        columns = {row[1] for row in db.execute("PRAGMA table_info(knowledge_document_versions)")}
        if "source_checksum" not in columns:
            db.execute("ALTER TABLE knowledge_document_versions ADD COLUMN source_checksum TEXT")
        if "original_artifact_path" not in columns:
            db.execute("ALTER TABLE knowledge_document_versions ADD COLUMN original_artifact_path TEXT")
        metadata_columns = {row[1] for row in db.execute("PRAGMA table_info(knowledge_metadata_revisions)")}
        for name, declaration in {
            "issuing_authority": "TEXT", "document_year": "INTEGER", "document_number": "TEXT",
            "issued_on": "TEXT", "evidence_json": "TEXT NOT NULL DEFAULT '{}'",
        }.items():
            if name not in metadata_columns:
                db.execute(f"ALTER TABLE knowledge_metadata_revisions ADD COLUMN {name} {declaration}")
        db.execute("""CREATE TABLE IF NOT EXISTS knowledge_metadata_extractions (
            id INTEGER PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
            content_checksum TEXT NOT NULL, extractor_version TEXT NOT NULL,
            payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
            UNIQUE(version_id, content_checksum, extractor_version))""")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS knowledge_semantic_generations (
                id TEXT PRIMARY KEY, version_id INTEGER NOT NULL REFERENCES knowledge_document_versions(id),
                chunker_version TEXT NOT NULL, config_json TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ix_knowledge_semantic_active
                ON knowledge_semantic_generations(version_id) WHERE active=1;
            CREATE TABLE IF NOT EXISTS knowledge_chunk_metadata (
                chunk_id TEXT PRIMARY KEY REFERENCES knowledge_chunks(id),
                generation_id TEXT NOT NULL REFERENCES knowledge_semantic_generations(id),
                char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
                heading_path_json TEXT NOT NULL, content_kind TEXT NOT NULL,
                links_json TEXT NOT NULL, table_headers_json TEXT NOT NULL,
                retrieval_text TEXT NOT NULL,
                CHECK(char_start >= 0 AND char_end > char_start)
            );
            CREATE INDEX IF NOT EXISTS ix_knowledge_chunk_metadata_generation
                ON knowledge_chunk_metadata(generation_id);
            CREATE TABLE IF NOT EXISTS knowledge_reviewed_chunks (
                chunk_id TEXT PRIMARY KEY REFERENCES knowledge_chunks(id),
                source_json TEXT NOT NULL
            );
        """)

    @staticmethod
    def active_chunk_sql(db: sqlite3.Connection, alias: str = "c") -> str:
        """Old read-only archives keep working without request-time migrations."""
        if not table_exists(db, "knowledge_semantic_generations"):
            return "1=1"
        return f"""(NOT EXISTS (SELECT 1 FROM knowledge_semantic_generations g
                    WHERE g.version_id={alias}.version_id AND g.active=1)
                OR EXISTS (SELECT 1 FROM knowledge_chunk_metadata a
                    JOIN knowledge_semantic_generations g ON g.id=a.generation_id
                    WHERE a.chunk_id={alias}.id AND g.active=1))"""

    @staticmethod
    def retrieval_text_sql(db: sqlite3.Connection, alias: str = "c") -> str:
        if not table_exists(db, "knowledge_chunk_metadata"):
            return f"{alias}.text"
        return f"COALESCE((SELECT a.retrieval_text FROM knowledge_chunk_metadata a WHERE a.chunk_id={alias}.id),{alias}.text)"

    @staticmethod
    def _document_key(kind: str, source_url: str, source_document_id: str | None) -> str:
        # Embedded images inherit their article URL in the legacy archive. Their
        # source IDs distinguish separate images from that same article.
        embedded_identity = source_document_id if kind == "EMBEDDED_IMAGE" else ""
        return sha256_text(f"{kind}\0{source_url}\0{embedded_identity}")

    @staticmethod
    def _version_checksum(markdown: str, source_checksum: str | None) -> str:
        return sha256_text(f"{source_checksum or ''}\0{markdown}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _preserve_original(self, source_root: Path, original_path: str | None,
                           source_checksum: str | None) -> str | None:
        """Copy a checksum-named raw file so later ingestion cannot overwrite it."""
        if not original_path or not source_checksum:
            return None
        source = source_root / original_path
        if not source.is_file():
            return None
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != source_checksum:
            return None
        destination = self.path.parent / "artifacts" / f"{source_checksum}{source.suffix.lower()}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            preserved_checksum = hashlib.sha256(destination.read_bytes()).hexdigest()
            if preserved_checksum != source_checksum:
                # A checksum-addressed artifact is immutable evidence.  Do not
                # overwrite a corrupt pre-existing file with whatever happens
                # to be in the current legacy source; an operator must restore
                # the artifact and retain the audit trail for the incident.
                raise ValueError(
                    "Artifact đã lưu không khớp checksum nguồn; không tự ghi đè evidence. "
                    "Hãy phục hồi artifact bằng bản gốc đã kiểm toán rồi import lại."
                )
        else:
            shutil.copyfile(source, destination)
        return str(destination.relative_to(self.path.parent))

    def rebuild_chunks(self, version_id: int, *, child_chars: int = 360, overlap: int = 48) -> int:
        """Build section parents and overlapping child retrieval chunks with page markers."""
        if child_chars < 200 or not 0 <= overlap < child_chars:
            raise ValueError("Kích thước child/overlap không hợp lệ")
        with self.connection() as db:
            row = db.execute("SELECT markdown FROM knowledge_document_versions WHERE id=?", (version_id,)).fetchone()
            if not row:
                raise ValueError("Không tìm thấy document version")
            text = row[0].strip()
            generation = db.execute("SELECT child_chars, overlap FROM knowledge_chunk_generations WHERE version_id=?", (version_id,)).fetchone()
            if db.execute("SELECT 1 FROM knowledge_semantic_generations WHERE version_id=? AND active=1", (version_id,)).fetchone():
                raise ValueError("Version đang dùng semantic generation; không chuyển ngầm về legacy")
            if generation:
                if tuple(generation) != (child_chars, overlap):
                    raise ValueError("Version đã có chunk generation; không thay config làm mất citation")
                return db.execute("SELECT count(*) FROM knowledge_chunks WHERE version_id=? AND level='CHILD'", (version_id,)).fetchone()[0]
            if not text:
                return 0
            db.execute("INSERT INTO knowledge_chunk_generations VALUES (?, ?, ?, ?)", (version_id, child_chars, overlap, self._now()))
            blocks = re.split(r"(?m)^(?=#{1,6}\s+)", text)
            parents = [block.strip() for block in blocks if block.strip()] or [text]
            count = 0
            current_page = None
            for parent_ordinal, parent in enumerate(parents):
                heading = re.search(r"(?m)^#{1,6}\s+(.+)$", parent)
                section = heading.group(1).strip() if heading else None
                page = re.search(r"(?m)^##\s+Trang\s+(\d+)\s*$", parent)
                current_page = int(page.group(1)) if page else current_page
                page_number = current_page
                parent_id = sha256_text(f"parent\0{version_id}\0{parent_ordinal}\0{parent}")
                db.execute("INSERT INTO knowledge_chunks VALUES (?, ?, NULL, 'PARENT', ?, ?, ?, ?, ?)",
                           (parent_id, version_id, parent_ordinal, section, page_number, page_number, parent))
                for start in range(0, len(parent), child_chars - overlap):
                    child = parent[start:start + child_chars].strip()
                    if not child:
                        continue
                    child_id = sha256_text(f"child\0{parent_id}\0{start}\0{child}")
                    db.execute("INSERT INTO knowledge_chunks VALUES (?, ?, ?, 'CHILD', ?, ?, ?, ?, ?)",
                               (child_id, version_id, parent_id, count, section, page_number, page_number, child))
                    db.execute("INSERT INTO knowledge_chunks_fts (chunk_id, text) VALUES (?, ?)", (child_id, child))
                    count += 1
            return count

    def build_semantic_chunks(self, version_id: int, *, child_chars: int = 800,
                              overlap: int = 100, parent_chars: int = 2400) -> int:
        """Append a source-preserving generation; retain all historical citation IDs."""
        from app.services.knowledge_chunking import CHUNKER_VERSION, semantic_chunks
        config = json.dumps({"child_chars": child_chars, "overlap": overlap,
                             "parent_chars": parent_chars}, sort_keys=True)
        # Validate even if this generation was built previously.
        if child_chars < 200 or not 0 <= overlap < child_chars or parent_chars < child_chars:
            raise ValueError("Kích thước child/overlap/parent không hợp lệ")
        with self.connection() as db:
            version = db.execute("SELECT * FROM knowledge_document_versions WHERE id=?", (version_id,)).fetchone()
            if not version:
                raise ValueError("Không tìm thấy document version")
            if version["conversion_status"] != "EXTRACTED":
                raise ValueError("Chỉ tạo chunk cho version EXTRACTED")
            generation_id = sha256_text(f"{CHUNKER_VERSION}\0{version_id}\0{version['content_checksum']}\0{config}")
            existing = db.execute("SELECT id FROM knowledge_semantic_generations WHERE id=?", (generation_id,)).fetchone()
            if not existing:
                chunks = semantic_chunks(version["markdown"], version["title"], child_chars=child_chars,
                                         overlap=overlap, parent_chars=parent_chars)
                db.execute("INSERT INTO knowledge_semantic_generations VALUES (?, ?, ?, ?, 0, ?)",
                           (generation_id, version_id, CHUNKER_VERSION, config, self._now()))
                ordinals = {level: db.execute("SELECT COALESCE(MAX(ordinal),-1)+1 FROM knowledge_chunks WHERE version_id=? AND level=?",
                                             (version_id, level)).fetchone()[0] for level in ("PARENT", "CHILD")}
                for group in chunks:
                    parent_id = None
                    for level, record in [("PARENT", group["parent"]), *[("CHILD", child) for child in group["children"]]]:
                        chunk_id = sha256_text(f"{generation_id}\0{level}\0{record['start']}\0{record['end']}")
                        db.execute("INSERT INTO knowledge_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (chunk_id, version_id, parent_id if level == "CHILD" else None, level,
                                    ordinals[level], record["section"], record["page_start"], record["page_end"], record["text"]))
                        db.execute("INSERT INTO knowledge_chunk_metadata VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (chunk_id, generation_id, record["start"], record["end"],
                                    json.dumps(record["heading_path"], ensure_ascii=False), record["content_kind"],
                                    json.dumps(record["links"], ensure_ascii=False),
                                    json.dumps(record["table_headers"], ensure_ascii=False), record["retrieval_text"]))
                        if level == "PARENT":
                            parent_id = chunk_id
                        ordinals[level] += 1
            # FTS is a derived active index, while chunks/vectors stay immutable.
            db.execute("UPDATE knowledge_semantic_generations SET active=0 WHERE version_id=?", (version_id,))
            db.execute("UPDATE knowledge_semantic_generations SET active=1 WHERE id=?", (generation_id,))
            db.execute("DELETE FROM knowledge_chunks_fts WHERE chunk_id IN (SELECT id FROM knowledge_chunks WHERE version_id=?)", (version_id,))
            db.execute("""INSERT INTO knowledge_chunks_fts (chunk_id,text)
                SELECT c.id,a.retrieval_text FROM knowledge_chunks c
                JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id
                WHERE a.generation_id=? AND c.level='CHILD'""", (generation_id,))
            return db.execute("""SELECT COUNT(*) FROM knowledge_chunks c JOIN knowledge_chunk_metadata a ON a.chunk_id=c.id
                WHERE a.generation_id=? AND c.level='CHILD'""", (generation_id,)).fetchone()[0]

    def import_legacy_archive(self, source_path: Path, actor: str = "legacy-bridge") -> dict[str, int | str]:
        """Copy legacy `documents` records without changing their verification state."""
        source_path = Path(source_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy kho nguồn: {source_path}")
        source = sqlite3.connect(source_path.resolve().as_uri() + "?mode=ro", uri=True)
        source.row_factory = sqlite3.Row
        try:
            tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "documents" not in tables:
                raise ValueError("Kho nguồn không có bảng documents của ingestion legacy")
            rows = list(source.execute(
                "SELECT id, kind, title, source_url, article_ids, published_at, conversion_status, markdown, markdown_path, original_path, checksum, warnings, imported_at FROM documents"
            ))
        finally:
            source.close()

        run_id = uuid4().hex
        now = self._now()
        imported = 0
        missing_original_artifacts = 0
        with self.connection() as db:
            db.execute(
                "INSERT INTO knowledge_ingestion_runs (id, kind, source_path, started_at, status, note) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, "LEGACY_BRIDGE", str(source_path), now, "RUNNING", "Imported without automatic verification"),
            )
            for row in rows:
                source_url = safe_http_url(row["source_url"])
                if source_url is None:
                    # Legacy rows normally fall back to their article URL. Refuse a
                    # source-less item because it cannot later support a citation.
                    continue
                kind = row["kind"] or "ATTACHMENT"
                document_id = self._document_key(kind, source_url, row["id"])
                canonical_source = f"{source_url}#legacy:{row['id']}" if kind == "EMBEDDED_IMAGE" else source_url
                db.execute(
                    "INSERT OR IGNORE INTO knowledge_documents (id, kind, canonical_source_url, created_at) VALUES (?, ?, ?, ?)",
                    (document_id, kind, canonical_source, now),
                )
                markdown = row["markdown"] or ""
                checksum = self._version_checksum(markdown, row["checksum"])
                artifact_path = self._preserve_original(source_path.parent, row["original_path"], row["checksum"])
                if kind in {"ATTACHMENT", "EMBEDDED_IMAGE"} and row["original_path"] and not artifact_path:
                    missing_original_artifacts += 1
                before = db.total_changes
                db.execute(
                    """INSERT OR IGNORE INTO knowledge_document_versions
                    (document_id, source_document_id, title, source_url, source_article_ids, published_at,
                     original_path, markdown_path, markdown, content_checksum, source_checksum,
                     conversion_status, conversion_warnings, original_artifact_path, imported_at, ingestion_run_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (document_id, row["id"], row["title"] or "Tài liệu không tên", source_url,
                     row["article_ids"] or "[]", row["published_at"], row["original_path"],
                     row["markdown_path"], markdown, checksum, row["checksum"], row["conversion_status"],
                     row["warnings"], artifact_path, row["imported_at"] or now, run_id),
                )
                if db.total_changes > before:
                    version_id = db.execute(
                        "SELECT id FROM knowledge_document_versions WHERE document_id=? AND content_checksum=?",
                        (document_id, checksum),
                    ).fetchone()[0]
                    self._append_metadata(
                        db, version_id=version_id, verification_status="NEEDS_REVIEW", document_type=None,
                        scope="UNKNOWN", program=None, cohort=None, effective_from=None, effective_to=None,
                        form_url=None, revoked_at=None, superseded_by_version_id=None,
                        note="Imported from legacy ingestion; operator review required", actor=actor,
                    )
                    db.execute("INSERT OR IGNORE INTO knowledge_links (from_version_id, to_url, relation, label) VALUES (?, ?, ?, ?)",
                               (version_id, source_url, "SOURCE", "Nguồn gốc lưu trong ingestion"))
                    imported += 1
            db.execute(
                "UPDATE knowledge_ingestion_runs SET status=?, completed_at=?, imported_count=? WHERE id=?",
                ("COMPLETED", self._now(), imported, run_id),
            )
        self.extract_metadata()
        return {"run_id": run_id, "source_rows": len(rows), "imported_versions": imported,
                "missing_original_artifacts": missing_original_artifacts}

    def _append_metadata(
        self, db: sqlite3.Connection, *, version_id: int, verification_status: str,
        document_type: str | None, scope: str, program: str | None, cohort: str | None,
        effective_from: str | None, effective_to: str | None, form_url: str | None,
        revoked_at: str | None, superseded_by_version_id: int | None, note: str, actor: str,
    ) -> int:
        program = program.strip() if program else None
        cohort = cohort.strip() if cohort else None
        if verification_status not in REVIEW_STATUSES:
            raise ValueError("verification_status không hợp lệ")
        if scope not in SCOPES:
            raise ValueError("scope phải là UNKNOWN, GLOBAL, PROGRAM hoặc PROGRAM_COHORT")
        if not note.strip() or not actor.strip():
            raise ValueError("Cần note audit và actor cho mọi lần rà soát metadata")
        effective_from = iso_date(effective_from, "effective_from")
        effective_to = iso_date(effective_to, "effective_to")
        revoked_at = iso_date(revoked_at, "revoked_at")
        safe_http_url(form_url)
        if effective_from and effective_to and effective_to < effective_from:
            raise ValueError("effective_to phải sau hoặc bằng effective_from")
        if scope == "UNKNOWN" and (program or cohort):
            raise ValueError("scope UNKNOWN không nhận program hoặc cohort chưa được xác định")
        if scope == "GLOBAL" and (program or cohort):
            raise ValueError("scope GLOBAL không nhận program hoặc cohort")
        if scope == "PROGRAM" and not program:
            raise ValueError("scope PROGRAM cần program")
        if scope == "PROGRAM" and cohort:
            raise ValueError("scope PROGRAM không nhận cohort; dùng PROGRAM_COHORT")
        if scope == "PROGRAM_COHORT" and (not program or not cohort):
            raise ValueError("scope PROGRAM_COHORT cần program và cohort")
        if verification_status == "VERIFIED":
            if not document_type or not effective_from or scope == "UNKNOWN":
                raise ValueError("VERIFIED cần document_type, effective_from và scope rõ ràng")
            if scope != "GLOBAL" and not program:
                raise ValueError("VERIFIED theo phạm vi cần program rõ ràng")
            if scope == "PROGRAM_COHORT" and not cohort:
                raise ValueError("VERIFIED theo khóa cần cohort rõ ràng")
        postgres = getattr(self, "dialect", "sqlite") == "postgresql"
        cursor = db.execute(
            """INSERT INTO knowledge_metadata_revisions
            (version_id, verification_status, document_type, scope, program, cohort, effective_from,
             effective_to, form_url, revoked_at, superseded_by_version_id, note, actor, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""" + (" RETURNING id" if postgres else ""),
            (version_id, verification_status, document_type, scope, program, cohort, effective_from,
             effective_to, form_url, revoked_at, superseded_by_version_id, note.strip(), actor.strip(), self._now()),
        )
        # PostgreSQL cursors have no lastrowid; the id comes back from RETURNING.
        return int(cursor.fetchone()[0] if postgres else cursor.lastrowid)

    def review_metadata(self, version_id: int, *, verification_status: str, document_type: str | None,
                        scope: str = "UNKNOWN", program: str | None = None, cohort: str | None = None,
                        effective_from: str | None = None, effective_to: str | None = None,
                        form_url: str | None = None, revoked_at: str | None = None,
                        superseded_by_version_id: int | None = None, note: str, actor: str,
                        details: dict[str, Any] | None = None) -> int:
        """Append an audit row; existing document/version content is never modified."""
        with self.connection() as db:
            version = db.execute("SELECT markdown FROM knowledge_document_versions WHERE id=?", (version_id,)).fetchone()
            if not version:
                raise ValueError("Không tìm thấy document version")
            previous = db.execute("SELECT * FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1",
                                  (version_id,)).fetchone()
            extras = {key: previous[key] if previous else None for key in
                      ('issuing_authority', 'document_year', 'document_number', 'issued_on')}
            evidence = json.loads(previous['evidence_json']) if previous else {}
            if not isinstance(evidence, dict):  # older reviews stored a list of findings; keep it, do not drop it
                evidence = {'previous_evidence': evidence}
            # A changed canonical value must not inherit the old value's quote.
            for field, value in {'document_type': document_type, 'scope': scope, 'program': program,
                                 'cohort': cohort, 'effective_from': effective_from,
                                 'effective_to': effective_to, 'form_url': form_url}.items():
                if previous and previous[field] != value:
                    evidence.pop(field, None)
            if details is not None:
                if not isinstance(details, dict) or set(details) - {*extras, 'evidence'}:
                    raise ValueError("Trường metadata bổ sung không hợp lệ")
                supplied_evidence = details.get('evidence', {})
                if not isinstance(supplied_evidence, dict):
                    raise ValueError("evidence phải là object field → trích đoạn nguyên văn")
                allowed_evidence = {*extras, 'document_type', 'scope', 'program', 'cohort',
                                    'effective_from', 'effective_to', 'form_url'}
                for field, quote in supplied_evidence.items():
                    if field not in allowed_evidence or not isinstance(quote, str) or not quote.strip() or quote not in version['markdown']:
                        raise ValueError("Căn cứ metadata phải là trích đoạn trong Markdown của version")
                for field in extras:
                    if field not in details:
                        continue
                    value = details[field]
                    if value is not None:
                        if field == 'document_year':
                            if type(value) is not int or not 1000 <= value <= 9999:
                                raise ValueError("document_year phải là năm bốn chữ số")
                        elif not isinstance(value, str) or not value.strip():
                            raise ValueError(f"{field} phải là chuỗi không rỗng hoặc null")
                        if field == 'issued_on':
                            value = iso_date(value, field)
                        if field not in supplied_evidence:
                            raise ValueError(f"Cần evidence cho {field}")
                        quote = supplied_evidence[field]
                        if field == 'issued_on':
                            parsed_date = date.fromisoformat(value)
                            date_patterns = (
                                re.escape(value),
                                rf"0?{parsed_date.day}[/.-]0?{parsed_date.month}[/.-]{parsed_date.year}",
                                rf"ngày\s+0?{parsed_date.day}\s+tháng\s+0?{parsed_date.month}\s+năm\s+{parsed_date.year}",
                            )
                            supported = any(re.search(rf"(?<!\d){pattern}(?!\d)", quote, re.IGNORECASE) for pattern in date_patterns)
                        else:
                            supported = str(value) in quote
                        if not supported:
                            raise ValueError(f"Giá trị {field} không xuất hiện trong căn cứ")
                    else:
                        evidence.pop(field, None)
                    extras[field] = value
                evidence.update(supplied_evidence)
                if extras['issued_on'] and extras['document_year'] and int(extras['issued_on'][:4]) != extras['document_year']:
                    raise ValueError("document_year không khớp issued_on")
            if superseded_by_version_id is not None and not db.execute(
                "SELECT 1 FROM knowledge_document_versions WHERE id=?", (superseded_by_version_id,)
            ).fetchone():
                raise ValueError("Không tìm thấy version thay thế")
            if superseded_by_version_id == version_id:
                raise ValueError("Version không thể tự thay thế chính nó")
            seen = {version_id}
            next_version = superseded_by_version_id
            while next_version is not None:
                if next_version in seen:
                    raise ValueError("Chuỗi version thay thế tạo cycle")
                seen.add(next_version)
                row = db.execute(
                    "SELECT superseded_by_version_id FROM knowledge_metadata_revisions WHERE version_id=? ORDER BY id DESC LIMIT 1",
                    (next_version,),
                ).fetchone()
                next_version = row[0] if row else None
            metadata_id = self._append_metadata(
                db, version_id=version_id, verification_status=verification_status, document_type=document_type,
                scope=scope, program=program, cohort=cohort, effective_from=effective_from,
                effective_to=effective_to, form_url=form_url, revoked_at=revoked_at,
                superseded_by_version_id=superseded_by_version_id, note=note, actor=actor,
            )
            db.execute("""UPDATE knowledge_metadata_revisions SET issuing_authority=?, document_year=?,
                document_number=?, issued_on=?, evidence_json=? WHERE id=?""",
                (*extras.values(), json.dumps(evidence, ensure_ascii=False), metadata_id))
            if form_url:
                postgres = getattr(self, "dialect", "sqlite") == "postgresql"
                db.execute(("INSERT INTO knowledge_links (from_version_id, to_url, relation, label) VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING"
                            if postgres else
                            "INSERT OR IGNORE INTO knowledge_links (from_version_id, to_url, relation, label) VALUES (?, ?, ?, ?)"),
                           (version_id, form_url, "FORM", "Liên kết biểu mẫu đã được operator rà soát"))
            return metadata_id

    def extract_metadata(self) -> int:
        """Append idempotent candidates for extracted versions, never review rows."""
        from app.services.knowledge_metadata import EXTRACTOR_VERSION, extract_candidates
        count = 0
        with self.connection() as db:
            for row in db.execute("SELECT id,markdown,content_checksum FROM knowledge_document_versions WHERE conversion_status='EXTRACTED'").fetchall():
                cursor = db.execute("""INSERT OR IGNORE INTO knowledge_metadata_extractions
                    (version_id,content_checksum,extractor_version,payload_json,created_at) VALUES (?,?,?,?,?)""",
                    (row['id'], row['content_checksum'], EXTRACTOR_VERSION,
                     json.dumps(extract_candidates(row['markdown']), ensure_ascii=False), self._now()))
                count += cursor.rowcount
        return count

    def register_conflict(self, version_id: int, conflicting_version_id: int, *,
                          note: str, actor: str) -> dict[str, int]:
        """Record an operator-confirmed conflict without changing either version.

        This registry deliberately records only known conflicts. It is not a
        semantic-difference detector: complementary documents can disagree in
        wording without being contradictory.
        """
        if version_id == conflicting_version_id:
            raise ValueError("Một conflict cần hai document version khác nhau")
        if not note.strip() or not actor.strip():
            raise ValueError("Cần note audit và actor khi đăng ký conflict")
        low, high = sorted((version_id, conflicting_version_id))
        with self.connection() as db:
            count = db.execute("SELECT count(*) FROM knowledge_document_versions WHERE id IN (?, ?)", (low, high)).fetchone()[0]
            if count != 2:
                raise ValueError("Không tìm thấy document version cho conflict")
            db.execute("INSERT OR IGNORE INTO knowledge_conflicts (version_low_id, version_high_id, created_at) VALUES (?, ?, ?)",
                       (low, high, self._now()))
            conflict_id = db.execute("SELECT id FROM knowledge_conflicts WHERE version_low_id=? AND version_high_id=?", (low, high)).fetchone()[0]
            cursor = db.execute("INSERT INTO knowledge_conflict_revisions (conflict_id, status, note, actor, created_at) VALUES (?, 'ACTIVE', ?, ?, ?)",
                                (conflict_id, note.strip(), actor.strip(), self._now()))
            return {"conflict_id": int(conflict_id), "conflict_revision_id": int(cursor.lastrowid)}

    def resolve_conflict(self, conflict_id: int, *, note: str, actor: str) -> int:
        """Append a resolution audit row; prior conflict history remains immutable."""
        if not note.strip() or not actor.strip():
            raise ValueError("Cần note audit và actor khi giải quyết conflict")
        with self.connection() as db:
            if not db.execute("SELECT 1 FROM knowledge_conflicts WHERE id=?", (conflict_id,)).fetchone():
                raise ValueError("Không tìm thấy conflict")
            cursor = db.execute("INSERT INTO knowledge_conflict_revisions (conflict_id, status, note, actor, created_at) VALUES (?, 'RESOLVED', ?, ?, ?)",
                                (conflict_id, note.strip(), actor.strip(), self._now()))
            return int(cursor.lastrowid)

    def conflicting_version_ids(self, version_id: int) -> list[int]:
        """Return counterparts from conflicts whose latest operator state is ACTIVE."""
        with self.read_connection() as db:
            table = table_exists(db, "knowledge_conflicts")
            if not table:
                return []
            rows = db.execute("""SELECT CASE WHEN c.version_low_id=? THEN c.version_high_id ELSE c.version_low_id END AS version_id
                FROM knowledge_conflicts c
                JOIN knowledge_conflict_revisions r ON r.id=(
                    SELECT id FROM knowledge_conflict_revisions WHERE conflict_id=c.id ORDER BY id DESC LIMIT 1
                ) WHERE (c.version_low_id=? OR c.version_high_id=?) AND r.status='ACTIVE'""",
                (version_id, version_id, version_id)).fetchall()
            return [int(row["version_id"]) for row in rows]

    def version(self, version_id: int) -> dict[str, Any] | None:
        """Return a version with its latest metadata revision, preserving audit history."""
        with self.read_connection() as db:
            row = db.execute(
                """SELECT v.*, m.id AS metadata_revision_id, m.verification_status, m.document_type,
                          m.scope, m.program, m.cohort, m.effective_from, m.effective_to, m.form_url,
                          m.revoked_at, m.superseded_by_version_id, m.note AS metadata_note, m.actor
                   FROM knowledge_document_versions v
                   LEFT JOIN knowledge_metadata_revisions m ON m.id=(
                       SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1
                   ) WHERE v.id=?""",
                (version_id,),
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            metadata = db.execute("SELECT * FROM knowledge_metadata_revisions WHERE id=?", (row['metadata_revision_id'],)).fetchone()
            for field in ('issuing_authority', 'document_year', 'document_number', 'issued_on'):
                result[field] = metadata[field] if metadata and field in metadata.keys() else None
            result['review_evidence'] = json.loads(metadata['evidence_json']) if metadata and 'evidence_json' in metadata.keys() else {}
            return result


def knowledge_store_from_settings(settings):
    url = getattr(settings, "knowledge_database_url", None)
    if not url:
        return KnowledgeStore(settings.knowledge_rag_path)
    from sqlalchemy.engine import make_url
    from app.services.postgres_knowledge import PostgresKnowledgeStore
    parsed = make_url(url).set(drivername="postgresql")
    password_file = getattr(settings, "knowledge_database_password_file", None)
    if password_file:
        parsed = parsed.set(password=Path(password_file).read_text().strip())
    return PostgresKnowledgeStore(parsed.render_as_string(hide_password=False))
