"""Explicit source identities must constrain every retrieval path before ranking."""
from pathlib import Path
import sqlite3

import pytest
from pydantic import ValidationError

from app.agents import academic_tools
from app.services.knowledge_retrieval import HybridRetriever
from app.services.knowledge_sources import canonical_source_url
from app.services.knowledge_store import KnowledgeStore
from tests.test_knowledge_retrieval import FakeEmbedder
from tests.test_rag_chat import settings


URL_A = 'https://dtdh.hnue.edu.vn/1013/1001'
URL_B = 'https://dtdh.hnue.edu.vn/1013/1002'


def archive(tmp_path: Path, *, review=False, sections=3):
    legacy = tmp_path / 'source-legacy.sqlite3'
    with sqlite3.connect(legacy) as db:
        db.execute('''CREATE TABLE documents (id TEXT PRIMARY KEY,kind TEXT,title TEXT,
            category TEXT,source_url TEXT,article_ids TEXT,published_at TEXT,effective_from TEXT,
            verification_status TEXT,conversion_status TEXT,markdown TEXT,markdown_path TEXT,
            original_path TEXT,checksum TEXT,warnings TEXT,imported_at TEXT)''')
        for identifier, url in (('A', URL_A), ('B', URL_B)):
            text = '\n\n'.join(f'# Mục {number}\n\nneedle học bổng nguồn {identifier} mục {number}'
                                for number in range(1, sections + 1))
            db.execute('''INSERT INTO documents VALUES (?, 'ARTICLE', ?, '', ?, '[]',
                NULL, NULL, 'NEEDS_REVIEW', 'EXTRACTED', ?, NULL, NULL, ?, '', '')''',
                (identifier, identifier, url, text, identifier))
    store = KnowledgeStore(tmp_path / 'source-rag.sqlite3')
    store.import_legacy_archive(legacy)
    with store.read_connection() as db:
        versions = {row['title']: row['id'] for row in db.execute('SELECT id,title FROM knowledge_document_versions')}
    for version in versions.values():
        store.review_metadata(version, verification_status='NEEDS_REVIEW' if review else 'VERIFIED',
                              document_type='POLICY', scope='GLOBAL', effective_from='2020-01-01',
                              note='Synthetic source fixture', actor='test')
        store.rebuild_chunks(version, child_chars=200, overlap=20)
    return store, versions


def search(monkeypatch, store, **kwargs):
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    return academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(
        query='needle học bổng', **kwargs))


def test_canonical_source_identity_preserves_document_query_and_normalizes_tracking():
    assert canonical_source_url('HTTPS://DTDH.HNUE.EDU.VN:443/1013/1001/?utm_source=test#section') == URL_A
    assert canonical_source_url('https://drive.google.com/open?id=file-A&usp=sharing') == 'https://drive.google.com/open?id=file-A'
    assert canonical_source_url('https://host.test/x?version=1') != canonical_source_url('https://host.test/x?version=2')
    assert canonical_source_url('http://host.test:80/a') == 'http://host.test/a'
    assert canonical_source_url('https://host.test:8443/a') == 'https://host.test:8443/a'


@pytest.mark.parametrize('value', ['file:///tmp/a', 'https://user:password@host.test/a',
                                   'https://host.test:bad/a', 'https://@host.test/a', 'https://host.test/a b', 'https://host.test\\evil/a'])
def test_invalid_source_urls_rejected_before_lookup(value):
    with pytest.raises(ValueError):
        canonical_source_url(value)
    with pytest.raises(ValidationError):
        academic_tools.OfficialDocumentSearchInput(query='needle', source_urls=[value])


@pytest.mark.parametrize('method', ['lexical', 'vector', 'hybrid'])
def test_scope_is_applied_before_ranking_in_each_branch(tmp_path, method):
    store, _ = archive(tmp_path)
    retriever, embedder = HybridRetriever(store), FakeEmbedder()
    retriever.index_vectors(embedder)
    args = ['needle học bổng'] if method == 'lexical' else ['needle học bổng', embedder]
    rows = getattr(retriever, method)(*args, source_urls=[URL_B], top_k=1)
    assert rows and {row['source_url'] for row in rows} == {URL_B}
    assert not getattr(retriever, method)(*args, source_urls=['https://dtdh.hnue.edu.vn/404'], top_k=1)


def test_review_rechecks_candidate_scope_and_never_expands_to_other_sources(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True)
    retriever = HybridRetriever(store)
    all_candidates = retriever.lexical('needle học bổng', review=True, top_k=20)
    links = retriever.discover_source_links('needle học bổng', candidates=all_candidates, source_urls=[URL_B])
    assert links and {link['source_url'] for link in links} == {URL_B}
    output = search(monkeypatch, store, source_urls=[URL_B])
    assert output['status'] == 'NEEDS_REVIEW'
    assert {ref['source_url'] for ref in output['reference_links']} == {URL_B}


def test_missing_explicit_source_returns_unknown_with_ready_hybrid_models(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True)
    config = settings(store.path, mode='hybrid')
    config.knowledge_embedding_model_path = '/synthetic/embedding'
    config.knowledge_reranker_model_path = '/synthetic/reranker'
    embedder = FakeEmbedder()
    HybridRetriever(store).index_vectors(embedder)

    class NoEligibleCandidates:
        def score(self, *args):
            pytest.fail('Chunks outside the requested source must never reach reranking')

    monkeypatch.setattr(academic_tools, 'get_settings', lambda: config)
    monkeypatch.setattr(academic_tools, '_local_embedder', lambda *a, **kw: embedder)
    monkeypatch.setattr(academic_tools, '_local_reranker', lambda *a, **kw: NoEligibleCandidates())
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(
        query='needle học bổng', source_urls=['https://dtdh.hnue.edu.vn/does-not-exist']))
    assert output['status'] == 'UNKNOWN' and not output['reference_links'] and output['data'] is None
    assert any('https://dtdh.hnue.edu.vn/does-not-exist' in warning for warning in output['warnings'])


def test_missing_source_does_not_disguise_unavailable_search_as_no_evidence(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path, mode='hybrid'))
    monkeypatch.setattr(HybridRetriever, 'lexical',
        lambda *a, **kw: pytest.fail('Unavailable hybrid search must not silently fall back to lexical'))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(
        query='needle học bổng', source_urls=['https://dtdh.hnue.edu.vn/does-not-exist']))
    assert output['status'] == 'ERROR'
    assert output['data'] is None and output['reference_links'] == []
    assert output['reference_mode'] is None and output['missing_data']


@pytest.mark.parametrize('review', [False, True])
def test_overview_retains_early_and_late_parents_without_url_dedup(tmp_path, monkeypatch, review):
    store, _ = archive(tmp_path, review=review, sections=9)
    output = search(monkeypatch, store, source_urls=[URL_A], source_mode='OVERVIEW', top_k=1)
    refs = output['reference_links'] if review else [item['citation'] for item in output['data']['evidence']]
    assert len(refs) == 9
    assert all(ref['source_url'] == URL_A for ref in refs)
    assert refs[0]['section'] == 'Mục 1' and refs[-1]['section'] == 'Mục 9'
    assert 'nguồn B' not in ' '.join(ref['excerpt'] for ref in refs)
    assert output['status'] == ('NEEDS_REVIEW' if review else 'OK')


def test_overview_rejects_revoked_and_wrong_program_sources(tmp_path, monkeypatch):
    store, versions = archive(tmp_path, review=True)
    store.review_metadata(versions['A'], verification_status='REVOKED', document_type='POLICY',
                          scope='GLOBAL', note='Withdraw fixture', actor='test')
    assert search(monkeypatch, store, source_urls=[URL_A], source_mode='OVERVIEW')['status'] == 'UNKNOWN'
    store.review_metadata(versions['B'], verification_status='NEEDS_REVIEW', document_type='POLICY',
                          scope='PROGRAM', program='TOAN', effective_from='2020-01-01',
                          note='Known scope', actor='test')
    assert search(monkeypatch, store, source_urls=[URL_B], source_mode='OVERVIEW', program='CNTT')['status'] == 'UNKNOWN'


def test_overview_excludes_historical_version_and_inactive_generation(tmp_path, monkeypatch):
    store, versions = archive(tmp_path, review=True)
    old = versions['A']
    with store.connection() as db:
        row = dict(db.execute('SELECT * FROM knowledge_document_versions WHERE id=?', [old]).fetchone())
        row['id'], row['content_checksum'], row['markdown'] = 3, 'new-version', '# New\n\nneedle active only'
        db.execute('INSERT INTO knowledge_document_versions (' + ','.join(row) + ') VALUES ('
                   + ','.join('?' * len(row)) + ')', list(row.values()))
    store.review_metadata(3, verification_status='NEEDS_REVIEW', document_type='POLICY', scope='GLOBAL',
                          effective_from='2020-01-01', note='New fixture', actor='test')
    store.rebuild_chunks(3, child_chars=200, overlap=20)
    store.build_semantic_chunks(3, child_chars=200, overlap=20, parent_chars=400)
    with store.read_connection() as db:
        active = {row[0] for row in db.execute('SELECT a.chunk_id FROM knowledge_chunk_metadata a '
                                              'JOIN knowledge_semantic_generations g ON g.id=a.generation_id WHERE g.active=1')}
    output = search(monkeypatch, store, source_urls=[URL_A], source_mode='OVERVIEW')
    assert output['reference_links']
    assert all(ref['version_id'] == 3 and ref['chunk_id'] in active for ref in output['reference_links'])
    assert 'nguồn A mục' not in ' '.join(ref['excerpt'] for ref in output['reference_links'])


def test_overview_caps_are_explicit_and_never_cut_chunks(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True, sections=130)
    output = search(monkeypatch, store, source_urls=[URL_A], source_mode='OVERVIEW')
    assert len(output['reference_links']) == 128 and output['warnings']
    coverage = output['reference_links'][0]['metadata']['retrieval_selection']['coverage']
    assert coverage['complete'] is False and coverage['omitted_parents'] == 2
    with store.read_connection() as db:
        for ref in output['reference_links']:
            assert ref['excerpt'] == db.execute('SELECT text FROM knowledge_chunks WHERE id=?', [ref['chunk_id']]).fetchone()[0]


def test_overview_requires_source_urls():
    with pytest.raises(ValidationError):
        academic_tools.OfficialDocumentSearchInput(query='tóm tắt', source_mode='OVERVIEW')


def test_mixed_overview_keeps_verified_evidence_and_review_references_separate(tmp_path, monkeypatch):
    store, versions = archive(tmp_path)
    store.review_metadata(versions['B'], verification_status='NEEDS_REVIEW', document_type='POLICY',
                          scope='GLOBAL', effective_from='2020-01-01', note='Review pending', actor='test')
    output = search(monkeypatch, store, source_urls=[URL_A, URL_B], source_mode='OVERVIEW')
    assert output['status'] == 'NEEDS_REVIEW'
    assert output['data']['citation_report']['status'] == 'VERIFIED'
    assert len(output['data']['evidence']) == 3 and len(output['reference_links']) == 3
    assert {item['citation']['source_url'] for item in output['data']['evidence']} == {URL_A}
    assert {ref['source_url'] for ref in output['reference_links']} == {URL_B}


def test_semantic_query_parameters_do_not_match_another_document(tmp_path, monkeypatch):
    store, _ = archive(tmp_path)
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_url=? WHERE title='A'", [URL_A + '?version=1'])
        db.execute("UPDATE knowledge_documents SET canonical_source_url=? WHERE canonical_source_url=?",
                   [URL_A + '?version=1', URL_A])
    result = search(monkeypatch, store, source_urls=[URL_A + '?version=2'])
    assert result['status'] == 'UNKNOWN' and not result['reference_links'] and result['data'] is None
    result = search(monkeypatch, store, source_urls=[URL_A + '?version=1&utm_source=test'])
    assert result['status'] == 'OK'


def test_overview_keeps_large_atomic_parent_and_reports_character_cap(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True, sections=2)
    with store.connection() as db:
        ids = [row[0] for row in db.execute("SELECT c.id FROM knowledge_chunks c JOIN knowledge_document_versions v ON v.id=c.version_id WHERE v.title='A' AND c.level='PARENT' ORDER BY c.ordinal")]
        db.execute('UPDATE knowledge_chunks SET text=? WHERE id=?', ['# Large\n' + 'a' * 60000, ids[0]])
        db.execute('UPDATE knowledge_chunks SET text=? WHERE id=?', ['# Tail\n' + 'b' * 40000, ids[1]])
    output = search(monkeypatch, store, source_urls=[URL_A], source_mode='OVERVIEW')
    assert len(output['reference_links']) == 1 and output['warnings']
    ref = output['reference_links'][0]
    assert len(ref['excerpt']) == 60008 and ref['excerpt'].endswith('a' * 60000)
    assert ref['metadata']['retrieval_selection']['coverage']['omitted_parents'] == 1


def test_scoped_search_keeps_distinct_relevant_sections_of_same_source(tmp_path, monkeypatch):
    store, _ = archive(tmp_path, review=True, sections=3)
    output = search(monkeypatch, store, source_urls=[URL_A], source_mode='SEARCH', top_k=2)
    assert output['status'] == 'NEEDS_REVIEW'
    refs = output['reference_links']
    assert len(refs) == 2
    assert len({(ref['version_id'], ref['chunk_id']) for ref in refs}) == 2
    assert {ref['source_url'] for ref in refs} == {URL_A}
    assert len({ref['section'] for ref in refs}) == 2
    # Content discovery keeps distinct sections within its context budget.
    unscoped = search(monkeypatch, store, top_k=5)
    assert len(unscoped['reference_links']) == 5
    assert len({(ref['version_id'], ref['chunk_id'])
                for ref in unscoped['reference_links']}) == 5
    assert {ref['source_url'] for ref in unscoped['reference_links']} == {URL_A, URL_B}


@pytest.mark.parametrize('review', [False, True])
@pytest.mark.parametrize('missing_kind', ['absent', 'revoked', 'filtered'])
def test_overview_marks_requested_source_without_accepted_content_missing(tmp_path, monkeypatch, review, missing_kind):
    store, versions = archive(tmp_path, review=review)
    missing_url = URL_B
    if missing_kind == 'absent':
        missing_url = 'https://dtdh.hnue.edu.vn/1013/not-in-archive'
    elif missing_kind == 'revoked':
        store.review_metadata(versions['B'], verification_status='REVOKED', document_type='POLICY',
                              scope='GLOBAL', note='Withdrawn fixture', actor='test')
    else:
        store.review_metadata(versions['B'], verification_status='NEEDS_REVIEW' if review else 'VERIFIED',
                              document_type='POLICY', scope='PROGRAM', program='TOAN',
                              effective_from='2020-01-01', note='Known other program', actor='test')
    output = search(monkeypatch, store, source_urls=[URL_A, missing_url], source_mode='OVERVIEW', program='CNTT')
    refs = output['reference_links'] if review else output['data']['evidence']
    assert len(refs) == 3
    for ref in refs:
        coverage = ref['metadata']['retrieval_selection']['coverage']
        assert coverage['complete'] is False
        assert coverage['missing_source_urls'] == [missing_url]
        assert coverage['available_parents'] == coverage['included_parents'] == 3


@pytest.mark.parametrize('review', [False, True])
def test_overview_alias_url_is_covered_by_document_identity(tmp_path, monkeypatch, review):
    store, _ = archive(tmp_path, review=review)
    current_url = 'https://dtdh.hnue.edu.vn/1013/current-source'
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_url=? WHERE title='A'", [current_url])
    # The original canonical URL and version URL are aliases of the same document.
    output = search(monkeypatch, store, source_urls=[URL_A, current_url], source_mode='OVERVIEW')
    refs = output['reference_links'] if review else output['data']['evidence']
    assert len(refs) == 3
    for ref in refs:
        coverage = ref['metadata']['retrieval_selection']['coverage']
        assert coverage['complete'] is True
        assert coverage['missing_source_urls'] == []
