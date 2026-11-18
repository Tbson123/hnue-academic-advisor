"""Real PostgreSQL integration tests, isolated in disposable QA schemas."""
import os
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import AppUser, UserTranscript, UserTranscriptRow
from app.agents.academic_tools import _citation_from_retrieval_row
from app.services.citation_verifier import verify_extractive_claims
from app.services.knowledge_retrieval import HybridRetriever, VectorIndexUnavailable
from app.services.knowledge_store import KnowledgeStoreUnavailable
from app.services.postgres_knowledge import PostgresKnowledgeStore
from scripts.migrate_to_postgres import migrate_archive
from tests.test_knowledge_retrieval import FakeEmbedder, scoped_store


@pytest.fixture
def pg_target():
    configured = os.environ.get('HNUE_TEST_POSTGRES_URL')
    password_file = os.environ.get('HNUE_TEST_POSTGRES_PASSWORD_FILE')
    if not configured or not password_file:
        pytest.skip('Requires an explicitly configured PostgreSQL integration target')
    url = make_url(configured).set(drivername='postgresql+psycopg',
        password=Path(password_file).read_text().strip())
    schema = 'qa_' + uuid4().hex
    yield url, schema
    # Only this fixture's newly created synthetic schema is removed.
    engine = create_engine(url, hide_parameters=True)
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
    engine.dispose()


@pytest.fixture
def pg_rag(pg_target, tmp_path):
    url, schema = pg_target
    source = scoped_store(tmp_path)
    HybridRetriever(source).index_vectors(FakeEmbedder())
    report = migrate_archive(source.path, url, kind='rag', schema=schema)
    assert report['verified'] and all(table['verified'] for table in report['tables'].values())
    configured = url.set(drivername='postgresql', query={'options': f'-csearch_path={schema},public'})
    return PostgresKnowledgeStore(configured.render_as_string(hide_password=False)), source, url, schema


def test_pg_vector_is_native_and_metadata_filter_precedes_limit(pg_rag):
    store, source, url, schema = pg_rag
    retriever = HybridRetriever(store)
    actual = retriever.vector('needle', FakeEmbedder(), top_k=1)
    assert len(actual) == 1 and actual[0]['title'] == 'global'
    assert 'vector_json' not in actual[0]
    expected = HybridRetriever(source).vector('needle', FakeEmbedder(), program='CNTT', cohort='K70')
    rows = retriever.vector('needle', FakeEmbedder(), program='CNTT', cohort='K70')
    assert {r['chunk_id'] for r in rows} == {r['chunk_id'] for r in expected}
    assert all(r['vector'] == pytest.approx(1) for r in rows)
    with store.read_connection() as connection:
        column = connection.execute('SELECT udt_name,is_generated FROM information_schema.columns '
            'WHERE table_schema=? AND table_name=? AND column_name=?',
            (schema, 'knowledge_chunk_vectors', 'embedding')).fetchone()
    assert column[0] == 'vector' and column[1] == 'ALWAYS'


def test_pg_full_text_hybrid_and_parent_citation_keep_verification(pg_rag):
    store, _, _, _ = pg_rag
    rows = HybridRetriever(store).hybrid('needle global', FakeEmbedder())
    assert rows and rows[0]['bm25'] > 0 and rows[0]['vector'] > 0
    citation = _citation_from_retrieval_row(store, rows[0])
    report = verify_extractive_claims(store, [citation.excerpt], [citation])
    assert report.status == 'VERIFIED'
    assert citation.retrieval_scores.bm25 is not None


def test_pg_rejects_unknown_model_and_dimensions_but_empty_scope_is_normal(pg_rag):
    store, _, _, _ = pg_rag
    retriever = HybridRetriever(store)
    class Missing(FakeEmbedder):
        model_id = 'different-model'
    class WrongDimension(FakeEmbedder):
        def encode(self, texts): return [[1, 2, 3] for _ in texts]
    with pytest.raises(VectorIndexUnavailable):
        retriever.vector('needle', Missing())
    with pytest.raises(ValueError, match='số chiều'):
        retriever.vector('needle', WrongDimension())
    assert retriever.vector('needle', Missing(), document_types=['FORM']) == []


def test_pg_read_context_cannot_change_source_status(pg_rag):
    store, _, _, _ = pg_rag
    with pytest.raises(KnowledgeStoreUnavailable):
        with store.read_connection() as connection:
            connection.execute("UPDATE knowledge_metadata_revisions SET verification_status='REVOKED'")
    assert HybridRetriever(store).lexical('needle')


def test_migration_refuses_nonempty_target_without_overwriting(pg_rag):
    store, source, url, schema = pg_rag
    before = HybridRetriever(store).lexical('needle')
    with pytest.raises(ValueError, match='not empty'):
        migrate_archive(source.path, url, kind='rag', schema=schema)
    assert HybridRetriever(store).lexical('needle') == before


def test_account_data_json_versions_owner_and_sequences_survive_migration(pg_target, tmp_path):
    url, schema = pg_target
    source_path = tmp_path/'accounts.sqlite3'
    source = create_engine(f'sqlite:///{source_path}')
    Base.metadata.create_all(source)
    with Session(source) as db:
        db.add(AppUser(id=42, username='qa-owner', password_hash='synthetic-hash'))
        db.add(UserTranscript(id=7, owner_user_id=42, version=1))
        db.add(UserTranscriptRow(id='row-1', transcript_id=7, position=0, payload={'course_code': 'TEST101', 'grade_point': 0}))
        db.commit()
    report = migrate_archive(source_path, url, kind='app', schema=schema)
    assert report['verified']
    configured = url.set(query={'options': f'-csearch_path={schema},public'})
    target = create_engine(configured, hide_parameters=True)
    with Session(target) as db:
        saved = db.get(UserTranscriptRow, 'row-1')
        assert db.get(UserTranscript, 7).owner_user_id == 42 and saved.payload == {'course_code': 'TEST101', 'grade_point': 0}
        user = AppUser(username='qa-other', password_hash='synthetic-hash')
        db.add(user); db.commit()
        assert user.id > 42
    source.dispose(); target.dispose()
