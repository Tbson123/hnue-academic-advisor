from pathlib import Path
import sqlite3

import pytest

from app.services.knowledge_store import KnowledgeStore


def make_legacy(path: Path, markdown: str = "# Điều 1\n\nNội dung") -> None:
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE documents (
        id TEXT PRIMARY KEY, kind TEXT, title TEXT, category TEXT, source_url TEXT,
        article_ids TEXT, published_at TEXT, effective_from TEXT, verification_status TEXT,
        conversion_status TEXT, markdown TEXT, markdown_path TEXT, original_path TEXT,
        checksum TEXT, warnings TEXT, imported_at TEXT)""")
    db.execute("""INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
        "legacy-1", "ATTACHMENT", "Quy định mẫu", "Quy chế", "https://hnue.edu.vn/rule.pdf",
        '["12"]', "2026-01-01", None, "NEEDS_REVIEW", "EXTRACTED", markdown,
        "markdown/legacy-1.md", "originals/legacy-1.pdf", "original-checksum", "", "2026-01-01T00:00:00+00:00",
    ))
    db.commit()
    db.close()


def test_legacy_bridge_creates_immutable_version_and_needs_review(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")

    result = store.import_legacy_archive(legacy)

    assert result["imported_versions"] == 1
    version = store.version(1)
    assert version["verification_status"] == "NEEDS_REVIEW"
    assert version["markdown"] == "# Điều 1\n\nNội dung"
    assert version["metadata_note"] == "Imported from legacy ingestion; operator review required"


def test_bridge_keeps_old_version_when_legacy_content_changes(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy, "Bản một")
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.import_legacy_archive(legacy)
    db = sqlite3.connect(legacy)
    db.execute("UPDATE documents SET markdown=? WHERE id='legacy-1'", ("Bản hai",))
    db.commit()
    db.close()

    store.import_legacy_archive(legacy)

    with store.connection() as db:
        rows = db.execute("SELECT markdown FROM knowledge_document_versions ORDER BY id").fetchall()
    assert [row[0] for row in rows] == ["Bản một", "Bản hai"]


def test_verified_review_requires_explicit_scope_and_effective_metadata(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.import_legacy_archive(legacy)

    with pytest.raises(ValueError, match="effective_from"):
        store.review_metadata(1, verification_status="VERIFIED", document_type="POLICY", note="Đã đối chiếu", actor="admin")
    with pytest.raises(ValueError, match="PROGRAM_COHORT"):
        store.review_metadata(1, verification_status="VERIFIED", document_type="POLICY", scope="PROGRAM_COHORT", effective_from="2026-01-01", note="Đã đối chiếu", actor="admin")

    revision = store.review_metadata(
        1, verification_status="VERIFIED", document_type="POLICY", scope="GLOBAL",
        effective_from="2026-01-01", form_url="https://hnue.edu.vn/forms/rule", note="Đã đối chiếu bản gốc", actor="admin",
    )
    version = store.version(1)
    assert revision == version["metadata_revision_id"]
    assert version["verification_status"] == "VERIFIED"
    assert version["form_url"] == "https://hnue.edu.vn/forms/rule"


def test_review_rejects_unsafe_form_url_and_keeps_prior_audit(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    store = KnowledgeStore(tmp_path / "knowledge.sqlite3")
    store.import_legacy_archive(legacy)

    with pytest.raises(ValueError, match="http"):
        store.review_metadata(1, verification_status="NEEDS_REVIEW", document_type=None,
                              form_url="javascript:alert(1)", note="Kiểm tra link", actor="admin")
    with store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_metadata_revisions").fetchone()[0] == 1


def test_embedded_images_from_one_article_remain_distinct_documents(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    db = sqlite3.connect(legacy)
    db.execute("UPDATE documents SET kind='EMBEDDED_IMAGE', source_url='https://dtdh.hnue.edu.vn/1013/12', checksum='image-checksum-1' WHERE id='legacy-1'")
    db.execute("""INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (
        "legacy-image-2", "EMBEDDED_IMAGE", "Ảnh hai", "Quy chế", "https://dtdh.hnue.edu.vn/1013/12",
        '["12"]', None, None, "NEEDS_REVIEW", "EXTRACTED", "Nội dung ảnh hai", None,
        "originals/image-2.png", "image-checksum-2", "", "2026-01-01T00:00:00+00:00",
    ))
    db.commit()
    db.close()
    store = KnowledgeStore(tmp_path / "rag.sqlite3")

    store.import_legacy_archive(legacy)

    with store.read_connection() as db:
        assert db.execute("SELECT COUNT(DISTINCT document_id) FROM knowledge_document_versions").fetchone()[0] == 2


def test_metadata_scope_and_supersession_cycles_are_rejected(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy, "Bản một")
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)
    db = sqlite3.connect(legacy)
    db.execute("UPDATE documents SET markdown='Bản hai' WHERE id='legacy-1'")
    db.commit()
    db.close()
    store.import_legacy_archive(legacy)

    with pytest.raises(ValueError, match="GLOBAL"):
        store.review_metadata(1, verification_status="NEEDS_REVIEW", document_type=None,
                              scope="GLOBAL", program="CNTT", note="Sai phạm vi", actor="admin")
    with pytest.raises(ValueError, match="tự thay thế"):
        store.review_metadata(1, verification_status="REVOKED", document_type="POLICY",
                              superseded_by_version_id=1, note="Tự thay", actor="admin")
    store.review_metadata(2, verification_status="REVOKED", document_type="POLICY",
                          superseded_by_version_id=1, note="Bản hai thay thế bản một", actor="admin")
    with pytest.raises(ValueError, match="cycle"):
        store.review_metadata(1, verification_status="REVOKED", document_type="POLICY",
                              superseded_by_version_id=2, note="Tạo vòng", actor="admin")


def test_bridge_preserves_checksum_named_artifact_when_legacy_file_changes(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    original = tmp_path / "originals/legacy-1.pdf"
    original.parent.mkdir()
    original.write_bytes(b"ban goc mot")
    checksum = __import__("hashlib").sha256(original.read_bytes()).hexdigest()
    db = sqlite3.connect(legacy)
    db.execute("UPDATE documents SET checksum=? WHERE id='legacy-1'", (checksum,))
    db.commit()
    db.close()
    store = KnowledgeStore(tmp_path / "rag.sqlite3")

    result = store.import_legacy_archive(legacy)
    original.write_bytes(b"ban goc bi ghi de")

    version = store.version(1)
    assert result["missing_original_artifacts"] == 0
    assert (tmp_path / version["original_artifact_path"]).read_bytes() == b"ban goc mot"


def test_bridge_refuses_a_corrupt_checksum_named_artifact(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy)
    original = tmp_path / "originals/legacy-1.pdf"
    original.parent.mkdir()
    original.write_bytes(b"ban goc da kiem toan")
    checksum = __import__("hashlib").sha256(original.read_bytes()).hexdigest()
    db = sqlite3.connect(legacy)
    db.execute("UPDATE documents SET checksum=? WHERE id='legacy-1'", (checksum,))
    db.commit()
    db.close()
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    preserved = tmp_path / "artifacts" / f"{checksum}.pdf"
    preserved.parent.mkdir()
    preserved.write_bytes(b"file bi hong")

    with pytest.raises(ValueError, match="không tự ghi đè evidence"):
        store.import_legacy_archive(legacy)
    assert preserved.read_bytes() == b"file bi hong"


def test_chunks_keep_parent_section_and_page_boundary(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy, "# Quy định\n\n## Trang 7\n\nĐiều kiện học bổng " + "rất dài " * 100)
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)

    assert store.rebuild_chunks(1, child_chars=200, overlap=20) > 1
    with store.read_connection() as db:
        parent = db.execute("SELECT section, page_start FROM knowledge_chunks WHERE level='PARENT' ORDER BY ordinal DESC LIMIT 1").fetchone()
        children = db.execute("SELECT count(*) FROM knowledge_chunks WHERE level='CHILD'").fetchone()[0]
    assert parent[0] == "Trang 7" and parent[1] == 7 and children > 1


def test_nested_heading_children_inherit_page_and_chunk_generation_is_immutable(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    make_legacy(legacy, "# Quy định\n\n## Trang 12\n\nNội dung trang " + "dài " * 80 + "\n\n### Điều nhỏ\n\nNội dung tiếp theo " + "rất dài " * 80)
    store = KnowledgeStore(tmp_path / "rag.sqlite3")
    store.import_legacy_archive(legacy)

    count = store.rebuild_chunks(1, child_chars=200, overlap=20)
    with store.read_connection() as db:
        rows = db.execute("SELECT section, page_start, page_end FROM knowledge_chunks WHERE level='CHILD' ORDER BY ordinal").fetchall()
        generation = db.execute("SELECT child_chars, overlap FROM knowledge_chunk_generations WHERE version_id=1").fetchone()
    assert count == len(rows) and count > 1
    page_sections = [row for row in rows if row[0] in {"Trang 12", "Điều nhỏ"}]
    assert all(row[1] == 12 and row[2] == 12 for row in page_sections)
    assert {row[0] for row in page_sections} >= {"Trang 12", "Điều nhỏ"}
    assert tuple(generation) == (200, 20)

    with pytest.raises(ValueError, match="không thay config"):
        store.rebuild_chunks(1, child_chars=240, overlap=20)
    assert store.rebuild_chunks(1, child_chars=200, overlap=20) == count
