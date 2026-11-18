import io
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

import pytest

from app.services.knowledge_inference import RemoteKnowledgeModels


def client(tmp_path):
    token = tmp_path / "inference.token"
    token.write_text("test-only-secret")
    return RemoteKnowledgeModels("http://127.0.0.1:18739", "embedding-v1", "reranker-v1", token)


def reply(model, values):
    return io.BytesIO(json.dumps({"model_id": model, "values": values}).encode())


def test_embedding_batches_preserve_order_and_pin_identity(monkeypatch, tmp_path):
    remote = client(tmp_path)
    requests = []
    def send(request, timeout):
        payload = json.loads(request.data)
        assert request.get_header("Authorization") == "Bearer test-only-secret"
        assert payload["model_id"] == "embedding-v1"
        requests.append(payload)
        return reply("embedding-v1", [[1, 0] if int(t) % 2 else [0, 1] for t in payload["texts"]])
    monkeypatch.setattr(remote.opener, "open", send)
    vectors = remote.encode([str(i) for i in range(65)])
    assert [len(request["texts"]) for request in requests] == [32, 32, 1]
    assert vectors == [[1., 0.] if i % 2 else [0., 1.] for i in range(65)]


@pytest.mark.parametrize("values", [[[0, 0]], [[float("nan"), 1]], [[2, 1]], [], [[1, 0], [0, 1]]])
def test_embedding_rejects_corrupt_or_missing_vectors(monkeypatch, tmp_path, values):
    remote = client(tmp_path)
    monkeypatch.setattr(remote.opener, "open", lambda *a, **k: reply("embedding-v1", values))
    with pytest.raises(ValueError):
        remote.encode(["a question"])


def test_rejects_model_change_instead_of_using_wrong_index(monkeypatch, tmp_path):
    remote = client(tmp_path)
    monkeypatch.setattr(remote.opener, "open", lambda *a, **k: reply("embedding-v2", [[1, 0]]))
    with pytest.raises(ValueError, match="identity"):
        remote.encode(["a question"])


def test_scores_use_reranker_identity_and_all_source_text(monkeypatch, tmp_path):
    remote = client(tmp_path)
    source = "A complete source. " * 500
    def send(request, timeout):
        assert json.loads(request.data) == {"model_id": "reranker-v1", "query": "q", "texts": [source]}
        return reply("reranker-v1", [0.7])
    monkeypatch.setattr(remote.opener, "open", send)
    assert remote.score("q", [source]) == [0.7]


@pytest.mark.parametrize("values", [[float("inf")], [], [1, 2]])
def test_rejects_invalid_scores(monkeypatch, tmp_path, values):
    remote = client(tmp_path)
    monkeypatch.setattr(remote.opener, "open", lambda *a, **k: reply("reranker-v1", values))
    with pytest.raises(ValueError):
        remote.score("q", ["source"])


def test_network_failure_keeps_secrets_out_of_message(monkeypatch, tmp_path):
    remote = client(tmp_path)
    def fail(*a, **k):
        raise URLError("test-only-secret")
    monkeypatch.setattr(remote.opener, "open", fail)
    with pytest.raises(RuntimeError) as error:
        remote.encode(["private query"])
    assert "test-only-secret" not in str(error.value)
    assert "private query" not in str(error.value)


def test_remote_failure_does_not_fall_back_to_lexical(monkeypatch, tmp_path):
    from app.agents import academic_tools as tools
    config = SimpleNamespace(knowledge_retrieval_mode="hybrid", knowledge_embedding_model_path=None,
        knowledge_inference_url="http://127.0.0.1:18739", knowledge_embedding_model_id="embedding-v1",
        knowledge_reranker_model_id="reranker-v1", knowledge_inference_token_file=tmp_path / "missing")
    monkeypatch.setattr(tools, "get_settings", lambda: config)
    monkeypatch.setattr(tools.HybridRetriever, "lexical", lambda *a, **k: pytest.fail("Unexpected lexical fallback"))
    with pytest.raises(tools.OfficialRetrievalUnavailable):
        tools._retrieve_official_documents(None, tools.OfficialDocumentSearchInput(query="question"))


def test_hybrid_and_sparse_retry_use_remote_models_without_local_load(monkeypatch, tmp_path):
    from app.agents import academic_tools as tools
    remote = client(tmp_path)
    config = SimpleNamespace(knowledge_retrieval_mode="hybrid", knowledge_embedding_model_path=None,
        knowledge_inference_url="http://127.0.0.1:18739", knowledge_embedding_model_id=remote.model_id,
        knowledge_reranker_model_id=remote.reranker_id, knowledge_inference_token_file=tmp_path / "inference.token")
    monkeypatch.setattr(tools, "get_settings", lambda: config)
    monkeypatch.setattr(tools, "RemoteKnowledgeModels", lambda *a, **k: remote)
    def forbidden(*a, **k):
        pytest.fail("remote configuration loaded a local model")
    monkeypatch.setattr(tools, "_local_embedder", forbidden)
    monkeypatch.setattr(tools, "_local_reranker", forbidden)
    calls = []
    monkeypatch.setattr(tools.HybridRetriever, "hybrid", lambda *a, **k: calls.append((a, k)) or [])
    data = tools.OfficialDocumentSearchInput(query="question")
    assert tools._retrieve_official_documents(None, data)[0] == "HYBRID"
    assert calls[-1][0][2:] == (remote, remote)
    assert tools._retrieve_official_documents(None, data, sparse_retry=True)[0] == "SPARSE_RERANK"
    assert calls[-1][1]["reranker"] is remote and len(calls[-1][0]) == 2
