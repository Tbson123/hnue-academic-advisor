from app.agents import academic_tools, advisor
from app.services.knowledge_store import KnowledgeStore
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_knowledge_retrieval import ready
from tests.test_rag_chat import settings


def source_store(tmp_path):
    store = ready(tmp_path)
    with store.connection() as db:
        db.execute("UPDATE knowledge_documents SET kind='ARTICLE'")
        db.execute("UPDATE knowledge_document_versions SET source_url='https://dtdh.hnue.edu.vn/1014/123'")
    store.review_metadata(1, verification_status='NEEDS_REVIEW', document_type=None, scope='UNKNOWN',
                          note='Source awaiting review', actor='test')
    return store


def test_unreviewed_article_is_navigation_not_policy_evidence(tmp_path, monkeypatch):
    store = source_store(tmp_path)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query='học bổng'))
    assert output['status'] == 'NEEDS_REVIEW'
    assert output['data'] is None
    assert len(output['reference_links']) == 1
    source = output['reference_links'][0]
    with store.read_connection() as db:
        assert source['excerpt'] == db.execute('SELECT text FROM knowledge_chunks WHERE id=? AND version_id=?',
                                               (source['chunk_id'], source['version_id'])).fetchone()[0]
    response = advisor._deterministic_response('test', 'test', [
        {'call_id': 'source', 'name': 'search_official_documents', 'arguments': {}, 'output': output},
    ])
    assert response.status == 'UNKNOWN'
    assert not response.citations
    assert any('https://dtdh.hnue.edu.vn/1014/123' in section.items for section in response.sections)
    assert output['missing_data']
    assert response.missing_inputs == output['missing_data']
    assert response.tool_calls[0]['output']['reference_links'][0]['excerpt'] == source['excerpt']
    assert 'Học bổng hỗ trợ sinh viên' in ' '.join(section.content for section in response.sections)
    assert not HybridRetriever(store).lexical('học bổng')


def test_discovery_excludes_revoked_and_external_sources(tmp_path):
    store = source_store(tmp_path)
    retriever = HybridRetriever(store)
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_url='https://evil.example/a'")
    assert not retriever.discover_source_links('học bổng')
    with store.connection() as db:
        db.execute("UPDATE knowledge_document_versions SET source_url='https://dtdh.hnue.edu.vn/1014/123'")
    store.review_metadata(1, verification_status='REVOKED', document_type=None, scope='UNKNOWN', note='Withdrawn', actor='test')
    assert not retriever.discover_source_links('học bổng')


def test_payment_query_guard_always_requests_documents():
    plan = advisor._fallback_execution_plan('thanh toán online ở đâu')
    assert any(step.tool == 'search_official_documents' for step in plan.steps)


def test_source_excerpt_keeps_inner_links_and_review_state(tmp_path, monkeypatch):
    store = source_store(tmp_path)
    text = 'Học bổng: hướng dẫn tại [mẫu](https://hnue.edu.vn/forms/a.pdf). Không nộp khi chưa đủ hồ sơ.'
    with store.connection() as db:
        db.execute("UPDATE knowledge_chunks SET text=? WHERE level='PARENT'", (text,))
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query='học bổng'))
    assert output['status'] == 'NEEDS_REVIEW'
    assert output['reference_links'][0]['excerpt'] == text
    assert 'https://hnue.edu.vn/forms/a.pdf' in output['reference_links'][0]['embedded_urls']
    assert output['data'] is None


def test_oversized_parent_is_not_silently_truncated(tmp_path):
    store = source_store(tmp_path)
    with store.connection() as db:
        db.execute("UPDATE knowledge_chunks SET text=? WHERE level='PARENT'", ('học bổng ' * 2000,))
    assert not HybridRetriever(store).discover_source_links('học bổng')


def test_review_uses_configured_hybrid_and_keeps_scores(tmp_path, monkeypatch):
    from tests.test_knowledge_retrieval import FakeEmbedder
    store = source_store(tmp_path)
    embedder = FakeEmbedder()
    HybridRetriever(store).index_vectors(embedder)
    calls = []

    class Reranker:
        def score(self, query, texts):
            calls.append((query, texts))
            return [0.8] * len(texts)

    config = settings(store.path, mode='hybrid')
    config.knowledge_embedding_model_path = '/configured/embedding'
    config.knowledge_reranker_model_path = '/configured/reranker'
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: config)
    monkeypatch.setattr(academic_tools, '_local_embedder', lambda *a, **kw: embedder)
    monkeypatch.setattr(academic_tools, '_local_reranker', lambda *a: Reranker())
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query='học bổng'))
    assert output['reference_mode'] == 'HYBRID'
    assert output['status'] == 'NEEDS_REVIEW' and output['data'] is None
    assert calls
    scores = output['reference_links'][0]['retrieval_scores']
    assert all(scores[key] is not None for key in ('bm25', 'vector', 'rrf', 'reranker'))


def test_review_filters_known_contradictions_but_not_unknowns(tmp_path):
    store = source_store(tmp_path)
    retriever = HybridRetriever(store)
    assert retriever.lexical('học bổng', review=True, program='CNTT', document_types=['POLICY'])
    store.review_metadata(1, verification_status='NEEDS_REVIEW', document_type='FORM',
                          scope='PROGRAM_COHORT', program='TOAN', cohort='K70',
                          effective_from='2025-01-01', effective_to='2025-12-31',
                          note='Known constraints, pending review', actor='test')
    assert not retriever.lexical('học bổng', review=True, program='CNTT', effective_on='2025-06-01')
    assert not retriever.lexical('học bổng', review=True, document_types=['POLICY'], effective_on='2025-06-01')
    assert not retriever.lexical('học bổng', review=True, effective_on='2026-06-01')
    assert retriever.lexical('học bổng', review=True, program='TOAN', cohort='K70', effective_on='2025-06-01')
    assert not retriever.lexical('học bổng', program='TOAN', cohort='K70', effective_on='2025-06-01')


def test_review_missing_vector_reports_unavailable(tmp_path, monkeypatch):
    from tests.test_knowledge_retrieval import FakeEmbedder
    store = source_store(tmp_path)
    config = settings(store.path, mode='hybrid')
    config.knowledge_embedding_model_path = '/configured/embedding'
    config.knowledge_reranker_model_path = '/configured/reranker'
    monkeypatch.setattr(academic_tools, '_local_reranker', lambda *a: object())
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: config)
    monkeypatch.setattr(academic_tools, '_local_embedder', lambda *a, **kw: FakeEmbedder())
    output = academic_tools.search_official_documents(None, academic_tools.OfficialDocumentSearchInput(query='học bổng'))
    assert output['status'] == 'ERROR'
    assert output['data'] is None and not output['reference_links']
    assert output['reference_mode'] is None
    assert 'tìm kiếm' in ' '.join(output['missing_data'])


def test_source_candidates_are_reread_not_trusted(tmp_path):
    store = source_store(tmp_path)
    retriever = HybridRetriever(store)
    candidates = retriever.lexical('học bổng', review=True)
    candidates[0]['excerpt'] = 'invented source text'
    result = retriever.discover_source_links('học bổng', candidates=candidates)
    assert result and result[0]['excerpt'] != 'invented source text'
    store.review_metadata(1, verification_status='REVOKED', document_type=None, scope='UNKNOWN',
                          note='Withdrawn after search', actor='test')
    assert not retriever.discover_source_links('học bổng', candidates=candidates)


def article_archive(tmp_path, documents):
    """Import immutable fixture articles with the same bridge as production."""
    import sqlite3
    archive = tmp_path / 'navigation-legacy.sqlite3'
    with sqlite3.connect(archive) as db:
        db.execute('''CREATE TABLE documents (id TEXT PRIMARY KEY,kind TEXT,title TEXT,
            category TEXT,source_url TEXT,article_ids TEXT,published_at TEXT,effective_from TEXT,
            verification_status TEXT,conversion_status TEXT,markdown TEXT,markdown_path TEXT,
            original_path TEXT,checksum TEXT,warnings TEXT,imported_at TEXT)''')
        for article_id, title, text in documents:
            db.execute('''INSERT INTO documents VALUES (?, 'ARTICLE', ?, '', ?, '[]',
                '2024-04-05T08:57:00', NULL, 'NEEDS_REVIEW', 'EXTRACTED', ?, NULL, NULL,
                ?, '', '')''', (str(article_id), title,
                               f'https://dtdh.hnue.edu.vn/1014/{article_id}', text, str(article_id)))
    store = KnowledgeStore(tmp_path / 'navigation-rag.sqlite3')
    store.import_legacy_archive(archive)
    with store.read_connection() as db:
        versions = {row['title']: row['id'] for row in
                    db.execute('SELECT id,title FROM knowledge_document_versions')}
    for version in versions.values():
        store.rebuild_chunks(version, child_chars=200, overlap=20)
    return store, versions


def source_children(store, version):
    with store.read_connection() as db:
        return [dict(row) for row in db.execute('''SELECT c.id chunk_id,c.version_id,
            c.parent_chunk_id,c.text excerpt FROM knowledge_chunks c
            WHERE c.version_id=? AND c.level='CHILD' ORDER BY c.ordinal''', (version,))]


def test_payment_answer_keeps_direct_source_after_duplicate_child_pool_without_dumping_sources(tmp_path, monkeypatch):
    query = 'Em thanh toán học phí online ở đâu?'
    wrong = '# Các chương trình học bổng\n\n' + (
        'Học bổng hỗ trợ chi phí học tập, căn cứ pháp lý và các điều kiện xét hồ sơ. ' * 80
    ) + '\n\n[Quy định](https://legal.example/policy.pdf)'
    direct = (
        '# Thay đổi cổng thanh toán học phí\n\n'
        'Cổng thanh toán học phí của sinh viên thay đổi là:\n\n'
        '[**Mở cổng thanh toán**](https://payment.school.edu.vn/pay)'
    )
    store, versions = article_archive(tmp_path, [
        (456, 'Các chương trình học bổng', wrong),
        (457, 'Thay đổi cổng thanh toán học phí', direct),
    ])
    wrong_rows = source_children(store, versions['Các chương trình học bổng'])
    direct_rows = source_children(store, versions['Thay đổi cổng thanh toán học phí'])
    assert len(wrong_rows) > 8
    candidates = wrong_rows[:12] + direct_rows
    calls = []

    def ranked_lexical(_self, _query, **filters):
        if not filters.get('review'):
            return []
        calls.append(filters['top_k'])
        return candidates[:filters['top_k']]

    monkeypatch.setattr(HybridRetriever, 'lexical', ranked_lexical)
    monkeypatch.setattr(academic_tools, 'get_settings', lambda: settings(store.path))
    output = academic_tools.search_official_documents(None,
        academic_tools.OfficialDocumentSearchInput(query=query, search_intent='LINK', top_k=5))
    assert calls and calls[-1] > 8
    assert output['status'] == 'NEEDS_REVIEW' and output['data'] is None
    selected = output['reference_links'][0]
    assert selected['title'] == 'Thay đổi cổng thanh toán học phí'
    assert selected['navigation_links'][0]['url'] == 'https://payment.school.edu.vn/pay'
    response = advisor._deterministic_response('navigation', 'request', [
        {'call_id': 'source', 'name': 'search_official_documents',
         'arguments': {'query': query}, 'output': output},
    ])
    visible = ' '.join([response.summary, *(section.title + ' ' + section.content
                                           for section in response.sections)])
    assert len(response.sections) <= 2 and len(visible) < 700
    assert response.sections[0].items == ['https://payment.school.edu.vn/pay']
    assert 'học bổng' not in visible.casefold() and 'legal.example' not in visible
    assert '**' not in visible and '# ' not in visible
    assert response.status == 'UNKNOWN' and response.citations == []
    assert response.tool_calls[0]['output'] == output
    with store.read_connection() as db:
        stored = db.execute('SELECT text FROM knowledge_chunks WHERE id=? AND version_id=?',
                            (selected['chunk_id'], selected['version_id'])).fetchone()[0]
    assert response.tool_calls[0]['output']['reference_links'][0]['excerpt'] == stored
    assert stored not in visible


def test_best_matching_parent_is_selected_before_article_deduplication_and_budget(tmp_path):
    text = (
        '# Thông tin học phí\n\n'
        'Học bổng hỗ trợ chi phí học tập: [Quy định](https://legal.example/policy.pdf).\n\n'
        '# Cổng thanh toán\n\n'
        'Sinh viên thanh toán học phí tại cổng: '
        '[Cổng thanh toán](https://payment.school.edu.vn/pay).'
    )
    store, versions = article_archive(tmp_path, [(458, 'Thông tin học phí', text)])
    children = source_children(store, versions['Thông tin học phí'])
    with store.read_connection() as db:
        parents = {row['id']: row['text'] for row in
                   db.execute("SELECT id,text FROM knowledge_chunks WHERE level='PARENT'")}
    unrelated = [row for row in children if 'học bổng' in parents[row['parent_chunk_id']].casefold()]
    correct = [row for row in children if 'payment.school' in parents[row['parent_chunk_id']]]
    assert unrelated and correct and unrelated[0]['parent_chunk_id'] != correct[0]['parent_chunk_id']
    output = HybridRetriever(store).discover_source_links(
        'Em thanh toán học phí online ở đâu?', search_intent='LINK', top_k=1, candidates=unrelated * 10,
    )
    assert len(output) == 1
    assert output[0]['chunk_id'] == correct[0]['parent_chunk_id']
    assert output[0]['navigation_links'][0]['url'] == 'https://payment.school.edu.vn/pay'
    assert 'legal.example' not in output[0]['excerpt']
    assert output[0]['metadata']['retrieval_selection']['article_budget'] == 1
    assert output[0]['metadata']['retrieval_selection']['expanded_from_article'] is True


def test_navigation_preserves_strong_retrieval_when_reranker_demotes_direct_source(tmp_path, monkeypatch):
    direct = 'Sinh viên thanh toán học phí tại cổng: [Mở cổng](https://payment.school.edu.vn/pay).'
    store, versions = article_archive(tmp_path, [(459, 'Cổng học phí', direct)])
    target = source_children(store, versions['Cổng học phí'])[0]
    target = dict(target, bm25=100, retrieval_text=direct)
    noise = [dict(target, chunk_id=f'wrong-{i}', bm25=50-i, retrieval_text='Hướng dẫn thông báo học phí')
             for i in range(12)]
    monkeypatch.setattr(HybridRetriever, 'lexical', lambda *_args, **_kwargs: [target, *noise])

    class Reranker:
        def score(self, query, texts):
            return [-10 if 'payment.school' in text else 1 for text in texts]

    retriever = HybridRetriever(store)
    # Fake CHILD ids only exercise ranking; parent reads fall back to their
    # source excerpt. Discovery re-reads and rejects these ids below.
    rows = retriever.hybrid('thanh toán học phí online', reranker=Reranker(), review=True, search_intent='LINK', top_k=4)
    assert target['chunk_id'] in {row['chunk_id'] for row in rows}
    result = retriever.discover_source_links('thanh toán học phí online', candidates=rows, search_intent='LINK', top_k=1)
    assert result[0]['navigation_links'][0]['url'] == 'https://payment.school.edu.vn/pay'
    ranks = result[0]['metadata']['retrieval_selection']['retrieval_ranks']
    assert ranks['rrf_rank'] == 1 and ranks['reranker_rank'] > 4
