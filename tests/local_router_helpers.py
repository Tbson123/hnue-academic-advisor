"""Simulate Qwen wire output while exercising the actual local router adapter."""
import json
import secrets

import httpx

from tests.test_local_router import response, task, wire


def install_local_source_route(monkeypatch, config, *, query, intent="CONTENT",
                               indexes=(), scope="SPECIFIC_QUESTION"):
    config.dialogue_router_provider = "local"
    config.local_router_url = "http://router.invalid"
    config.local_router_model = "synthetic-router-for-integration"
    config.local_router_timeout_seconds = 1
    config.local_router_token_file = config.knowledge_rag_path.parent / "synthetic-router-token"
    config.local_router_token_file.write_text(secrets.token_hex(16))
    calls = []
    original = httpx.AsyncClient

    def handler(request):
        assert request.headers["authorization"] == "Bearer " + config.local_router_token_file.read_text()
        payload = json.loads(request.content)
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(payload["messages"], ensure_ascii=False)})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * (len(payload["content"].encode()) // 4)})
        calls.append(payload)
        assert len(calls) == 1, "A valid local plan must succeed on the first attempt"
        return response(wire([task(intent, query, selected_source_indexes=list(indexes), scope=scope)]))

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs:
        original(**kwargs, transport=httpx.MockTransport(handler)))
    return calls
