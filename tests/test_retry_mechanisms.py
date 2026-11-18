"""Retry/fallback bounds (user 11/11): one blip recovers by itself; a lasting outage takes the documented fallback."""
import asyncio
import io
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError

import httpx
import pytest

from app.services import gemini_invocation, knowledge_inference, local_router, router_v3

REAL_SLEEP = asyncio.sleep


class Coded(Exception):
    def __init__(self, code):
        super().__init__(f"code {code}")
        self.code = code


class Invoker:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    async def ainvoke(self, messages):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.parametrize("code", [500, 503, 504])
def test_gemini_server_errors_are_retried_once(monkeypatch, code):
    monkeypatch.setattr(gemini_invocation.asyncio, "sleep", lambda s: REAL_SLEEP(0))
    invoker = Invoker(Coded(code), "ok")
    assert asyncio.run(gemini_invocation.invoke_with_transient_retry(invoker, [])) == "ok" and invoker.calls == 2


@pytest.mark.parametrize("code", [429, 400, None])
def test_gemini_quota_and_client_errors_are_not_retried(code):
    invoker = Invoker(Coded(code) if code else ValueError("schema"), "never")
    with pytest.raises(Exception):
        asyncio.run(gemini_invocation.invoke_with_transient_retry(invoker, []))
    assert invoker.calls == 1


class Opener:
    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def open(self, request, timeout):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return io.BytesIO(json.dumps(outcome).encode())


def models(tmp_path, opener, monkeypatch):
    monkeypatch.setattr(knowledge_inference.time, "sleep", lambda s: None)
    token = tmp_path / "token"
    token.write_text(secrets.token_hex(16))
    m = knowledge_inference.RemoteKnowledgeModels("http://inference.invalid", "emb", "rr", token, timeout=5)
    m.opener = opener
    return m


def http_error(code):
    return HTTPError("http://inference.invalid/score", code, "x", {}, io.BytesIO(b""))


def test_inference_recovers_from_one_network_blip(tmp_path, monkeypatch):
    opener = Opener(URLError("reset"), {"model_id": "rr", "values": [0.5]})
    assert models(tmp_path, opener, monkeypatch).score("q", ["t"]) == [0.5] and opener.calls == 2


def test_inference_gives_up_after_three_server_errors(tmp_path, monkeypatch):
    opener = Opener(http_error(503), http_error(502), http_error(500))
    with pytest.raises(RuntimeError):
        models(tmp_path, opener, monkeypatch).score("q", ["t"])
    assert opener.calls == 3


def test_inference_does_not_retry_auth_errors_or_a_second_timeout(tmp_path, monkeypatch):
    opener = Opener(http_error(401))
    with pytest.raises(RuntimeError):
        models(tmp_path, opener, monkeypatch).score("q", ["t"])
    assert opener.calls == 1
    opener = Opener(TimeoutError(), TimeoutError(), {"model_id": "rr", "values": [1.0]})
    with pytest.raises(RuntimeError):
        models(tmp_path, opener, monkeypatch).score("q", ["t"])
    assert opener.calls == 2


PLAN = {"version": 3, "tasks": [{"id": "t1", "kind": "CONTENT", "request": "điều kiện hoãn thi", "selected_source_indexes": [],
        "scope": "SPECIFIC_QUESTION", "depends_on_task_ids": [], "filters": {"cohort": None, "program": None, "time_ref": None},
        "catalog_request": None, "tuition": None, "schedule": None}],
        "clarifications": [], "reply": {"kind": "NONE", "capability_ids": [], "text": ""}, "profile_updates": router_v3.EMPTY_PROFILE}
REAL_ASYNC, REAL_SYNC = httpx.AsyncClient, httpx.Client


def fake_router(monkeypatch, handler):
    monkeypatch.setattr(local_router.time, "sleep", lambda s: None)
    monkeypatch.setattr(local_router.asyncio, "sleep", lambda s: REAL_SLEEP(0))
    monkeypatch.setattr(local_router.httpx, "AsyncClient", lambda **kw: REAL_ASYNC(**kw, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(local_router.httpx, "Client", lambda **kw: REAL_SYNC(**kw, transport=httpx.MockTransport(handler)))


async def call(url="http://router.invalid", contract="v3"):
    with TemporaryDirectory() as folder:
        token = Path(folder) / "t"
        token.write_text(secrets.token_hex(16))
        return await local_router.route_local_conversation(
            url, "m", "em muốn hoãn thi", [{"role": "user", "content": "a"}, {"role": "assistant", "content": {"status": "OK"}}],
            5, token, contract=contract)


def ok_chat():
    return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(PLAN, ensure_ascii=False)}}]})


@pytest.mark.asyncio
async def test_v3_token_count_recovers_from_one_failure(monkeypatch):
    tokenize_calls = []

    def handler(request):
        if request.url.path.endswith("/tokenize"):
            tokenize_calls.append(1)
            return httpx.Response(503) if len(tokenize_calls) == 1 else httpx.Response(200, json={"tokens": [1] * 5})
        return ok_chat()
    fake_router(monkeypatch, handler)
    route, metrics = await call()
    assert route.intent == "BUSINESS" and len(tokenize_calls) == 2


@pytest.mark.asyncio
async def test_v3_token_count_down_three_times_falls_back(monkeypatch):
    fake_router(monkeypatch, lambda request: httpx.Response(503))
    with pytest.raises(local_router.LocalRouterFailure) as failure:
        await call()
    assert failure.value.reason == "TOKEN_COUNT_UNAVAILABLE"


@pytest.mark.asyncio
async def test_circuit_opens_after_three_unreachable_turns_and_closes_after_success(monkeypatch):
    sent = []
    down = {"value": True}

    def handler(request):
        sent.append(request.url.path)
        if down["value"]:
            raise httpx.ConnectError("refused")
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1] * 5})
        return ok_chat()
    fake_router(monkeypatch, handler)
    for _ in range(3):
        with pytest.raises(local_router.LocalRouterFailure):
            await call()
    before = len(sent)
    with pytest.raises(local_router.LocalRouterFailure) as failure:
        await call()
    assert failure.value.reason == "CIRCUIT_OPEN" and len(sent) == before  # no wait, no request
    assert local_router.circuit_state("http://router.invalid")["open"]
    # After the open window one turn probes again; a success closes the breaker.
    local_router._breakers["http://router.invalid"]["open_until"] = 0.0
    down["value"] = False
    route, _ = await call()
    assert route.intent == "BUSINESS" and local_router.circuit_state("http://router.invalid") == {"failures": 0, "open": False}


@pytest.mark.asyncio
async def test_bad_plans_do_not_trip_the_circuit(monkeypatch):
    def handler(request):
        if request.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"tokens": [1] * 5})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "not json"}}]})
    fake_router(monkeypatch, handler)
    for _ in range(4):
        with pytest.raises(local_router.LocalRouterFailure) as failure:
            await call()
        assert failure.value.kind == "PLAN"
    assert local_router.circuit_state("http://router.invalid")["failures"] == 0
