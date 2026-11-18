import sqlite3

from tests.test_knowledge_retrieval import ready
from app.services.citation_verifier import AdvisorCitation, verify_extractive_claims


def citation(store, version_id=1):
    with store.read_connection() as db:
        row = db.execute("""SELECT c.id,c.text,c.section,c.page_start,v.title,v.source_url,
            v.document_id,m.effective_from,m.form_url,m.verification_status
            FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id
            JOIN knowledge_metadata_revisions m ON m.id=(
                SELECT id FROM knowledge_metadata_revisions WHERE version_id=v.id ORDER BY id DESC LIMIT 1
            ) WHERE c.level='CHILD' AND v.id=? LIMIT 1""", (version_id,)).fetchone()
    return AdvisorCitation(chunk_id=row[0], document_id=row[6], document_version_id=version_id,
                           document_title=row[4], excerpt=row[1], source_url=row[5], section=row[2],
                           page=row[3], effective_from=row[7], form_url=row[8],
                           verification_status=row[9])


def verified(store, item, **filters):
    return verify_extractive_claims(store, [item.excerpt], [item], **filters)


def add_other_document(tmp_path, store):
    legacy = tmp_path / "other.sqlite3"
    db = sqlite3.connect(legacy)
    db.execute("""CREATE TABLE documents (id TEXT PRIMARY KEY,kind TEXT,title TEXT,category TEXT,
        source_url TEXT,article_ids TEXT,published_at TEXT,effective_from TEXT,verification_status TEXT,
        conversion_status TEXT,markdown TEXT,markdown_path TEXT,original_path TEXT,checksum TEXT,warnings TEXT,imported_at TEXT)""")
    db.execute("INSERT INTO documents VALUES ('other','ATTACHMENT','Hạn khác','', 'https://hnue.edu.vn/other.pdf','[]',NULL,NULL,'NEEDS_REVIEW','EXTRACTED','# Điều 2\\n\\n## Trang 4\\n\\nHạn nộp hồ sơ khác',NULL,NULL,'other','', '')")
    db.commit(); db.close()
    store.import_legacy_archive(legacy)
    store.review_metadata(2, verification_status="VERIFIED", document_type="POLICY", scope="GLOBAL",
                          effective_from="2020-01-01", note="checked", actor="admin")
    store.rebuild_chunks(2, child_chars=200, overlap=20)


def test_actual_extractive_claim_and_server_fields_verify(tmp_path):
    store = ready(tmp_path); item = citation(store)
    assert verified(store, item).status == "VERIFIED"


def test_forged_excerpt_page_title_url_and_negated_claim_are_rejected(tmp_path):
    store = ready(tmp_path); item = citation(store)
    assert verify_extractive_claims(store, ["Không " + item.excerpt], [item]).status == "UNKNOWN"
    for field, value in (("excerpt", "đã sửa"), ("page", 99), ("document_title", "Bịa đặt"),
                         ("source_url", "https://evil.example/forged"), ("form_url", "https://evil.example/form")):
        forged = item.model_copy(update={field: value})
        assert verify_extractive_claims(store, [forged.excerpt], [forged]).status == "UNKNOWN"


def test_scope_date_and_future_revocation_are_checked_at_the_requested_day(tmp_path):
    store = ready(tmp_path)
    store.review_metadata(1, verification_status="VERIFIED", document_type="POLICY", scope="PROGRAM",
                          program="CNTT", effective_from="2020-01-01", revoked_at="2030-01-01",
                          note="scoped", actor="admin")
    item = citation(store)
    assert verified(store, item, program="CNTT", effective_on="2026-01-01").status == "VERIFIED"
    assert verified(store, item, program="SP", effective_on="2026-01-01").status == "UNKNOWN"
    assert verified(store, item, program="CNTT", effective_on="2031-01-01").status == "UNKNOWN"


def test_same_document_scope_conflict_needs_review_but_other_program_does_not(tmp_path):
    store = ready(tmp_path)
    legacy = tmp_path / "legacy.sqlite3"
    db = sqlite3.connect(legacy); db.execute("UPDATE documents SET markdown='Bản khác về học bổng' WHERE id='a'"); db.commit(); db.close()
    store.import_legacy_archive(legacy)
    store.review_metadata(2, verification_status="VERIFIED", document_type="POLICY", scope="PROGRAM",
                          program="SP", effective_from="2020-01-01", note="SP", actor="admin")
    item = citation(store, 1)
    assert verified(store, item, effective_on="2026-01-01").status == "VERIFIED"
    store.review_metadata(2, verification_status="VERIFIED", document_type="POLICY", scope="GLOBAL",
                          effective_from="2020-01-01", note="global overlap", actor="admin")
    report = verified(store, item, effective_on="2026-01-01")
    assert report.status == "NEEDS_REVIEW" and report.conflict_detected


def test_registered_cross_document_conflict_is_found_even_when_other_document_is_not_retrieved(tmp_path):
    store = ready(tmp_path); add_other_document(tmp_path, store)
    registered = store.register_conflict(1, 2, note="Hai hạn nộp không thể cùng đúng", actor="reviewer")
    item = citation(store)
    report = verified(store, item, effective_on="2026-01-01")
    assert report.status == "NEEDS_REVIEW" and report.conflict_detected
    store.resolve_conflict(registered["conflict_id"], note="Đã đối chiếu quyết định mới", actor="reviewer")
    assert verified(store, item, effective_on="2026-01-01").status == "VERIFIED"
    again = store.register_conflict(1, 2, note="Mở lại sau khi có bản mới", actor="reviewer")
    assert again["conflict_id"] == registered["conflict_id"]
    assert again["conflict_revision_id"] != registered["conflict_revision_id"]
