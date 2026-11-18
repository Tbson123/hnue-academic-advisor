import pytest

from app.services.knowledge_retrieval import HybridRetriever, LocalSentenceTransformer
from tests.test_knowledge_retrieval import FakeEmbedder, _WindowModel, ready


@pytest.mark.parametrize('vector', [[], [0, 0], [float('nan')], [float('inf')],
    [1e308], ['invalid'], [None], None])
def test_embedding_adapter_rejects_invalid_model_vectors(tmp_path, vector):
    model_path = tmp_path / 'model'
    model_path.mkdir()
    (model_path / 'config.json').write_text('{}')
    adapter = LocalSentenceTransformer(model_path, max_tokens=5)

    class Model(_WindowModel):
        def encode(self, texts, **kwargs):
            return [vector for _ in texts]

    adapter._model = Model()
    with pytest.raises(ValueError, match='Embedding model trả vector không hợp lệ'):
        adapter.encode(['t1 t2'])


@pytest.mark.parametrize('vector', [[], [0, 0], [float('nan')], [float('inf')],
    [1e308], ['invalid'], [None], None])
def test_index_rejects_invalid_vectors_before_storing_any_chunk(tmp_path, vector):
    store = ready(tmp_path)
    retriever = HybridRetriever(store)
    original = retriever.lexical('học bổng')

    class Embedder(FakeEmbedder):
        def encode(self, texts):
            vectors = super().encode(texts)
            vectors[-1] = vector
            return vectors

    with pytest.raises(ValueError, match='Embedding adapter trả vector không hợp lệ'):
        retriever.index_vectors(Embedder())
    with store.read_connection() as db:
        assert db.execute('SELECT COUNT(*) FROM knowledge_chunk_vectors').fetchone()[0] == 0
    assert retriever.lexical('học bổng') == original
