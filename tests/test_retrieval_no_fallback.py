from types import SimpleNamespace

import pytest

from app.agents import academic_tools as tools
from app.services.knowledge_retrieval import VectorIndexUnavailable


@pytest.mark.parametrize('phase', ['initial', 'review', 'sparse_retry'])
@pytest.mark.parametrize('failure', [RuntimeError, VectorIndexUnavailable, ValueError])
def test_model_or_index_failure_returns_error_without_fallback(monkeypatch, phase, failure):
    config = SimpleNamespace(knowledge_retrieval_mode='hybrid', knowledge_inference_url='http://model',
        knowledge_embedding_model_path=None, knowledge_reranker_model_path=None)
    monkeypatch.setattr(tools, 'get_settings', lambda: config)
    monkeypatch.setattr(tools, 'knowledge_store_from_settings', lambda _: None)
    monkeypatch.setattr(tools, '_remote_models', lambda _: object())
    calls = []

    def hybrid(*args, **kwargs):
        calls.append(kwargs)
        if phase == 'review' and not kwargs.get('review'):
            return []
        raise failure('private backend error must not be exposed')

    def forbidden(*args, **kwargs):
        pytest.fail('A model/index failure triggered lexical fallback')

    monkeypatch.setattr(tools.HybridRetriever, 'hybrid', hybrid)
    monkeypatch.setattr(tools.HybridRetriever, 'lexical', forbidden)
    ctx = SimpleNamespace(document_retry=phase == 'sparse_retry')
    output = tools.search_official_documents(ctx, tools.OfficialDocumentSearchInput(query='học bổng'))
    assert output['status'] == 'ERROR'
    assert output['data'] is None and output['reference_links'] == []
    assert output['reference_mode'] is None
    assert len(calls) == (2 if phase == 'review' else 1)
    assert 'tìm kiếm' in ' '.join(output['missing_data']).lower()
    assert 'private backend error' not in str(output)


@pytest.mark.parametrize('mode,sparse_retry', [('hybrid', False), ('vector', False), ('hybrid', True)])
def test_missing_model_configuration_does_not_use_lexical(monkeypatch, mode, sparse_retry):
    config = SimpleNamespace(knowledge_retrieval_mode=mode, knowledge_inference_url=None,
        knowledge_embedding_model_path=None, knowledge_reranker_model_path=None)
    monkeypatch.setattr(tools, 'get_settings', lambda: config)
    monkeypatch.setattr(tools, 'knowledge_store_from_settings', lambda _: None)
    monkeypatch.setattr(tools.HybridRetriever, 'lexical',
        lambda *a, **kw: pytest.fail('Missing model configuration triggered lexical fallback'))
    result = tools.search_official_documents(SimpleNamespace(document_retry=sparse_retry),
        tools.OfficialDocumentSearchInput(query='học bổng'))
    assert result['status'] == 'ERROR' and result['data'] is None


def test_hybrid_requires_configured_reranker(monkeypatch):
    config = SimpleNamespace(knowledge_retrieval_mode='hybrid', knowledge_inference_url=None,
        knowledge_embedding_model_path='/embedding', knowledge_reranker_model_path=None)
    monkeypatch.setattr(tools, 'get_settings', lambda: config)
    monkeypatch.setattr(tools, 'knowledge_store_from_settings', lambda _: None)
    monkeypatch.setattr(tools, '_local_embedder', lambda *a, **kw: object())
    monkeypatch.setattr(tools.HybridRetriever, 'hybrid',
        lambda *a, **kw: pytest.fail('Hybrid search silently skipped its reranker'))
    result = tools.search_official_documents(None, tools.OfficialDocumentSearchInput(query='học bổng'))
    assert result['status'] == 'ERROR' and result['data'] is None
