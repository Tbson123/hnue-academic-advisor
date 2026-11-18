"""review_metadata on PostgreSQL: the new revision id comes from RETURNING (no lastrowid) and the form link
insert uses ON CONFLICT DO NOTHING (no SQLite OR IGNORE)."""
from contextlib import contextmanager

from app.services.knowledge_store import KnowledgeStore


class Cursor:
    def __init__(self, row=None, rows=()):
        self.row, self.rows = row, list(rows)

    def fetchone(self):
        return self.row


class Db:
    def __init__(self):
        self.sql = []

    def execute(self, sql, params=()):
        self.sql.append(sql)
        if sql.startswith("SELECT markdown"):
            return Cursor({"markdown": "Hà Nội, ngày 22 tháng 8 năm 2025"})
        if sql.startswith("SELECT * FROM knowledge_metadata_revisions"):
            return Cursor({"id": 1, "document_type": None, "scope": "UNKNOWN", "program": None, "cohort": None,
                           "effective_from": None, "effective_to": None, "form_url": None, "issuing_authority": None,
                           "document_year": None, "document_number": None, "issued_on": None, "evidence_json": "{}"})
        if "RETURNING id" in sql:
            return Cursor((77,))
        return Cursor()


class Store(KnowledgeStore):
    dialect = "postgresql"

    def __init__(self):
        self.db = Db()

    @contextmanager
    def connection(self):
        yield self.db


def test_postgres_review_returns_the_new_id_and_avoids_sqlite_syntax():
    store = Store()
    new_id = store.review_metadata(5, verification_status="VERIFIED", document_type="REGULATION", scope="GLOBAL",
                                   effective_from="2025-08-22", form_url="https://example.org/form.docx",
                                   note="ok", actor="test",
                                   details={"evidence": {"effective_from": "Hà Nội, ngày 22 tháng 8 năm 2025"}})
    assert new_id == 77
    assert not any("OR IGNORE" in sql for sql in store.db.sql)
    assert any("ON CONFLICT DO NOTHING" in sql for sql in store.db.sql)
