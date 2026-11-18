"""Authenticated Qwen router with bounded plan retries and typed fallback failures."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import time
from time import perf_counter

import httpx
from pydantic import ValidationError

from app.services.conversation_routing import DialogueRoute, SourceSearch, compact_context, validate_route
from app.services.router_plan import PROMPT, RouterPlanV2, available_sources, validate_plan, wire_schema

MAX_OUTPUT_TOKENS = 1024
MAX_SEARCHES = 4
SEARCH_KINDS = {"CONTENT", "FORM", "LINK", "PREVIEW"}


def system_prompt() -> str:
    return PROMPT + "\n\nOutput JSON schema:\n" + json.dumps(wire_schema(), ensure_ascii=False)


def plan_to_route(plan: RouterPlanV2, sources: list[dict]) -> DialogueRoute:
    """Map a plan onto DialogueRoute, which has one query list and no way to pause part of a request.

    A clarification therefore pauses the whole turn: the user answers, and the next turn plans again.
    """
    questions = list(dict.fromkeys(item.question for item in plan.clarifications))
    if questions:
        return DialogueRoute(intent="CONVERSATION", reply="\n".join(filter(None, [plan.conversation_reply, *questions])))
    if not plan.tasks:
        return DialogueRoute(intent="CONVERSATION", reply=plan.conversation_reply)
    # DialogueRoute has shared scope/URLs and no task DAG. Reject lossy mappings so
    # retry/fallback can understand the original request instead of silently dropping work.
    if any(task.depends_on_task_ids for task in plan.tasks):
        raise ValueError("DialogueRoute cannot preserve per-task dependencies")
    if sum(task.kind == "CATALOG" for task in plan.tasks) > 1:
        raise ValueError("DialogueRoute cannot preserve multiple catalog requests")
    source_tasks = [task for task in plan.tasks if task.kind in SEARCH_KINDS]
    if len({task.scope for task in source_tasks}) > 1:
        raise ValueError("DialogueRoute cannot preserve mixed whole-document and specific scopes")
    if (source_tasks and source_tasks[0].scope == "SPECIFIC_QUESTION"
            and len({tuple(sorted(task.selected_source_indexes)) for task in source_tasks}) > 1):
        raise ValueError("DialogueRoute cannot preserve different per-task source selections")
    url_by_index = {item["index"]: item["url"] for item in sources}
    searches, urls, catalog, whole_document = [], [], None, False
    for task in plan.tasks:
        urls += [url_by_index[index] for index in task.selected_source_indexes]
        if task.kind == "CATALOG":
            catalog = catalog or task.catalog_request
        elif task.kind in SEARCH_KINDS:
            if task.scope == "WHOLE_DOCUMENT":
                whole_document = whole_document or bool(task.selected_source_indexes)
            else:
                searches.append(SourceSearch(query=task.request, search_intent=task.kind))
    only_records = all(task.kind == "RECORDS" for task in plan.tasks)
    presentation = ("AUTO" if only_records else
                    "IMAGES" if any(task.kind in {"FORM", "PREVIEW"} for task in plan.tasks) else "TEXT")
    searches = list({(item.query, item.search_intent): item for item in searches}.values())
    urls = list(dict.fromkeys(urls))
    if len(searches) > MAX_SEARCHES or len(urls) > MAX_SEARCHES:
        raise ValueError("DialogueRoute supports at most four source requests and four selected URLs")
    return DialogueRoute(intent="BUSINESS", search_requests=searches, catalog_request=catalog,
                         source_urls=urls,
                         source_mode="OVERVIEW" if whole_document else "SEARCH", presentation=presentation)


class LocalRouterFailure(Exception):
    """Only safe reason codes are printable; failed outputs stay ephemeral for Gemini."""

    def __init__(self, kind: str, reason: str, attempts: list[dict], failed_plans: list[dict], metrics: dict):
        super().__init__(f"Local router {kind}: {reason}")
        self.kind = kind
        self.reason = reason
        self.attempts = attempts
        self.failed_plans = failed_plans if kind == "PLAN" else []
        self.metrics = metrics


def _v3_select(base_url: str, token: str, message: str, messages: list[dict], score=None):
    """Training-identical v3 history: stored messages -> pairs -> budgeted selection. Tokens are counted by the
    router's own tokenizer (llama-server /tokenize) on the compact JSON the training budget counted."""
    from app.services import router_v3
    full = router_v3.full_history(messages)
    cache: dict[str, int] = {}
    with httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=10, headers={"Authorization": "Bearer " + token},
                      trust_env=False, follow_redirects=False) as client:
        def count(msgs):
            text = router_v3.history_json(msgs)
            if text not in cache:
                for attempt in range(1, 4):  # same bound as the v2 token preflight: 3 tries, short backoff
                    try:
                        response = client.post("tokenize", json={"content": text, "add_special": False})
                        response.raise_for_status()
                        tokens = response.json()["tokens"]
                        if not isinstance(tokens, list):
                            raise ValueError("INVALID_TOKEN_COUNT")
                        break
                    except (httpx.HTTPError, ValueError, KeyError, TypeError):
                        if attempt == 3:
                            raise
                        time.sleep(.2 * attempt)
                cache[text] = len(tokens)
            return cache[text]
        return router_v3.select(message, full, budget=router_v3.HISTORY_BUDGET, tau=router_v3.TAU,
                                count_tokens=count, score=score)


# Circuit breaker (per router URL, this process). When the router is unreachable, every turn would otherwise wait
# for all attempts (up to ~45 s) before the Gemini fallback. After BREAKER_FAILURES consecutive unreachable turns,
# skip Qwen for BREAKER_SECONDS and go straight to the fallback; then let one turn probe Qwen again.
# Bad plans do not count: the server answered.
BREAKER_FAILURES = 3
BREAKER_SECONDS = 60.0
_breakers: dict[str, dict] = {}


def _unreachable(failure: "LocalRouterFailure") -> bool:
    return failure.kind == "CONNECTION" or (failure.kind == "CONTEXT" and failure.reason == "TOKEN_COUNT_UNAVAILABLE")


def reset_circuit() -> None:
    _breakers.clear()


def circuit_state(base_url: str) -> dict:
    state = _breakers.get(base_url, {"failures": 0, "open_until": 0.0})
    return {"failures": state["failures"], "open": time.monotonic() < state["open_until"]}


async def route_local_conversation(base_url: str, model: str, message: str, *args, **kwargs):
    state = _breakers.setdefault(base_url, {"failures": 0, "open_until": 0.0})
    if time.monotonic() < state["open_until"]:
        raise LocalRouterFailure("CONNECTION", "CIRCUIT_OPEN", [], [], {
            "duration_ms": 0.0, "input_characters": 0, "attempts": 0, "attempt_results": [],
            "circuit": {"failures": state["failures"], "retry_in_seconds":
                        round(state["open_until"] - time.monotonic(), 1)}})
    try:
        result = await _route_local_conversation(base_url, model, message, *args, **kwargs)
    except LocalRouterFailure as failure:
        if _unreachable(failure):
            state["failures"] += 1
            if state["failures"] >= BREAKER_FAILURES:
                state["open_until"] = time.monotonic() + BREAKER_SECONDS
        raise
    state["failures"], state["open_until"] = 0, 0.0
    return result


def _read_token(token_file: Path | None) -> str:
    if token_file is None:
        raise ValueError("TOKEN_FILE_REQUIRED")
    try:
        token = Path(token_file).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raise ValueError("TOKEN_FILE_UNREADABLE") from None
    if not token or any(not 33 <= ord(c) <= 126 for c in token):
        raise ValueError("TOKEN_FILE_INVALID")
    return token


def _redact(value, token: str):
    if isinstance(value, str):
        return value.replace(token, "[REDACTED]")
    if isinstance(value, dict):
        return {_redact(key, token): _redact(item, token) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, token) for item in value]
    return value


async def _route_local_conversation(base_url: str, model: str, message: str,
                                   history: list[dict], timeout_seconds: float,
                                   token_file: Path | None = None, *, input_token_limit: int | None = None,
                                   retry_invalid_plan: bool = True, python_dispatch: bool = False,
                                   on_progress=None, adapter_id: int | None = None,
                                   context_format: str = "structured", contract: str = "v2",
                                   account_profile: dict | None = None,
                                   history_score=None):
    """contract="v3": `history` is the chat's stored messages; the v3 input/selection is built here exactly as in
    training (router_v3), and the v3 plan is converted to v2 before the unchanged validation/dispatch below.
    history_score(query, texts) -> scores is the app reranker, used only when the history exceeds the budget."""
    from app.services.qwen_context import SelectedHistory
    if contract not in {"v2", "v3"}:
        raise ValueError("UNKNOWN_ROUTER_CONTRACT")
    v3 = contract == "v3"
    if v3:
        adapter_id = None  # the v3 model is merged; no runtime adapter
        selected_history = False
        payload = context = sources = None  # built after the token counter is reachable
        user = system = ""
    else:
        selected_history = isinstance(history, SelectedHistory)
        from app.services.router_context_wire import router_payload
        payload = router_payload(message, history, context_format=context_format)
        context, sources = payload['history'], payload['available_sources']
        user = json.dumps(payload, ensure_ascii=False)
        system = system_prompt()
    if adapter_id is not None and input_token_limit is None:
        input_token_limit = 8192
    started = perf_counter()
    attempts, failed_plans = [], []

    def progress(phase, text, attempt=1, total=3):
        if on_progress is not None:
            on_progress({'phase': phase, 'message': text, 'attempt': attempt, 'max_attempts': total})

    def metrics():
        return {"duration_ms": round((perf_counter() - started) * 1000, 2),
                "input_characters": len(system) + len(user), "attempts": len(attempts),
                "attempt_results": list(attempts)}

    def failure(kind, reason):
        return LocalRouterFailure(kind, reason, list(attempts), list(failed_plans), metrics())

    try:
        token = _read_token(token_file)
    except ValueError as exc:
        raise failure("CONFIGURATION", str(exc)) from None

    try:
        endpoint = httpx.URL(base_url)
        if endpoint.scheme not in {"http", "https"} or not endpoint.host or endpoint.userinfo:
            raise ValueError("Invalid endpoint")
    except (httpx.InvalidURL, ValueError):
        raise failure("CONFIGURATION", "ROUTER_URL_INVALID") from None

    # Do not send the header through a redirect, environment proxy, or exception text.
    v3_info = None
    if v3:
        from app.services import router_v3
        try:
            async with asyncio.timeout(min(timeout_seconds, 15)):
                kept, v3_info = await asyncio.to_thread(
                    _v3_select, base_url, token, message, list(history), history_score)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
            raise failure("CONTEXT", "TOKEN_COUNT_UNAVAILABLE") from None
        context = kept
        sources = router_v3.sources(message, kept)
        payload = router_v3.payload(message, kept, v3_info, sources,
                                    router_v3.chat_profile(list(history), base=account_profile))
        user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        system = router_v3.SYSTEM_PROMPT
    async with httpx.AsyncClient(base_url=base_url.rstrip("/") + "/", timeout=None,
                                 headers={"Authorization": "Bearer " + token},
                                 trust_env=False, follow_redirects=False) as client:
        prompt = None
        if input_token_limit is not None:
            for preflight in range(1, 4):
                try:
                    # Count the actual server template before generation.
                    async with asyncio.timeout(min(timeout_seconds, 5)):
                        template = await client.post("apply-template", json={"messages": [
                            {"role": "system", "content": system}, {"role": "user", "content": user}],
                            "chat_template_kwargs": {"enable_thinking": False}})
                        template.raise_for_status()
                        prompt = template.json()["prompt"]
                        if not isinstance(prompt, str):
                            raise ValueError("INVALID_TEMPLATE")
                        tokenized = await client.post("tokenize", json={"content": prompt, "add_special": True})
                        tokenized.raise_for_status()
                        tokens = tokenized.json()["tokens"]
                        if not isinstance(tokens, list) or not all(type(item) is int for item in tokens):
                            raise ValueError("INVALID_TOKEN_COUNT")
                        if len(tokens) + MAX_OUTPUT_TOKENS + 128 > input_token_limit:
                            raise failure("CONTEXT", "INPUT_TOO_LARGE")
                    break
                except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError):
                    if preflight == 3:
                        raise failure("CONTEXT", "TOKEN_COUNT_UNAVAILABLE") from None
                    progress('ROUTER_RETRY', f'Đang kết nối lại Qwen — lần {preflight + 1}/3.', preflight + 1)
                    await asyncio.sleep(.2 * preflight)
        attempts_config = ((0, 22), (0.3, 23), (0.3, 24)) if retry_invalid_plan else ((0, 22),)
        for number, (temperature, seed) in enumerate(attempts_config, 1):
            progress('ROUTER' if number == 1 else 'ROUTER_RETRY',
                'Qwen đang xử lý yêu cầu.' if number == 1 else f'Đang thử lại Qwen — lần {number}/{len(attempts_config)}.',
                number, len(attempts_config))
            attempt = {"attempt": number, "temperature": temperature, "seed": seed}
            attempts.append(attempt)
            try:
                async with asyncio.timeout(min(timeout_seconds, 15)):
                    if adapter_id is not None:
                        if prompt is None:
                            template = await client.post('apply-template', json={'messages': [
                                {'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                'chat_template_kwargs': {'enable_thinking': False}})
                            template.raise_for_status()
                            prompt = template.json()['prompt']
                        response = await client.post('completion', json={
                            'prompt': prompt, 'n_predict': MAX_OUTPUT_TOKENS,
                            'temperature': temperature, 'seed': seed, 'cache_prompt': False,
                            'stream': False, 'json_schema': wire_schema(),
                            'lora': [{'id': adapter_id, 'scale': 1.0}]})
                    elif v3:
                        # As measured on val/eval_locked: no schema-constrained decoding (user 11/11), greedy first.
                        response = await client.post("v1/chat/completions", json={
                            "model": model, "temperature": temperature, "seed": seed,
                            **({"top_k": 1} if temperature == 0 else {}),
                            "max_tokens": MAX_OUTPUT_TOKENS, "stream": False,
                            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
                    else:
                        response = await client.post("v1/chat/completions", json={
                            "model": model, "temperature": temperature, "seed": seed,
                            "max_tokens": MAX_OUTPUT_TOKENS, "stream": False,
                            "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                            "response_format": {"type": "json_schema", "json_schema": {
                                "name": "RouterPlanV2", "strict": True, "schema": wire_schema()}}})
                    response.raise_for_status()
            except (TimeoutError, httpx.HTTPError) as exc:
                reason = ("TIMEOUT" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else
                          f"HTTP_{exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else "CONNECTION_ERROR")
                attempt["reason"] = reason
                retryable = (not isinstance(exc, httpx.HTTPStatusError)
                             or exc.response.status_code in {408, 429, 500, 502, 503, 504})
                if retryable and number < len(attempts_config):
                    await asyncio.sleep(.2 * number)
                    continue
                raise failure("CONNECTION", reason) from None

            raw, reason = response.text.replace(token, "[REDACTED]"), "INVALID_RESPONSE"
            try:
                # Never retain a server response that happens to echo the authentication header.
                envelope = _redact(json.loads(raw), token)
                if adapter_id is not None:
                    from app.services.qwen_context import effective_lora
                    reason = 'FINETUNED_ADAPTER_NOT_CONFIRMED'
                    if not effective_lora(envelope, adapter_id, 1.0):
                        raise ValueError(reason)
                    choice = {'message': {'content': envelope['content']},
                        'finish_reason': ('stop' if envelope.get('stop') is True
                            and not envelope.get('truncated') and envelope.get('stop_type') != 'limit'
                            else 'length')}
                else:
                    choice = envelope["choices"][0]
                raw = choice["message"]["content"]
                if choice["finish_reason"] != "stop":
                    reason = "TRUNCATED"
                    raise ValueError(reason)
                reason = "INVALID_JSON"
                parsed = _redact(json.loads(raw), token)
                raw = json.dumps(parsed, ensure_ascii=False)
                reason = "PLAN_REJECTED"
                plan3 = None
                if v3:
                    from app.services.router_v3 import PlanV3, to_v2
                    plan3 = PlanV3.model_validate(parsed)
                    parsed = to_v2(plan3)
                plan = validate_plan(parsed, sources)
                reason = "ROUTE_REJECTED"
                compiled = None
                if python_dispatch:
                    from app.services.router_dispatch import compile_document_plan, dispatch_route
                    compiled = compile_document_plan(plan, sources)
                # SelectedHistory may keep an original user URL as row metadata
                # because the old rewritten query omitted it. Validate against the
                # same authorized inventory as validate_plan, not generic history.
                validation_context = ([{'content': {'source_urls': [item['url'] for item in sources]}}]
                                      if selected_history or v3 else context)
                route = validate_route(dispatch_route(plan, sources) if compiled is not None
                                       else plan_to_route(plan, sources), message, validation_context)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                attempt["reason"] = reason
                if isinstance(exc, ValidationError):
                    detail = [{"type": item["type"], "location": item["loc"], "message": item["msg"]}
                              for item in exc.errors(include_input=False, include_context=False, include_url=False)]
                elif isinstance(exc, json.JSONDecodeError):
                    detail = {"message": exc.msg, "line": exc.lineno, "column": exc.colno}
                elif type(exc) is ValueError:
                    detail = {"message": str(exc)}
                else:
                    detail = {"message": "Missing or invalid completion envelope/content"}
                # Pydantic's input/ctx are omitted; still redact any header echo in diagnostics.
                detail = _redact(detail, token)
                failed_plans.append({"attempt": number, "output": raw, "reason": reason, "detail": detail})
                continue
            attempt["reason"] = None
            result_metrics = metrics()
            # A catalog alongside record work is not the catalog-only fast path.
            result_metrics["requires_planner"] = any(task.kind == "RECORDS" for task in plan.tasks)
            if compiled is not None:
                result_metrics['_execution_plan'] = compiled.model_dump(mode='json')
                result_metrics['dispatch'] = 'PYTHON'
            # Private orchestration data, consumed before public trace construction.
            result_metrics["_clarifications"] = [item.question for item in plan.clarifications]
            result_metrics['_context_queries'] = (
                [{'query': task.request, 'search_intent': task.kind} for task in plan.tasks]
                if (not plan.clarifications and not plan.conversation_reply
                    and all(task.kind in SEARCH_KINDS for task in plan.tasks)) else [])
            if plan3 is not None:
                from app.services.router_v3 import turn_view
                result_metrics['contract'] = 'v3'
                result_metrics['history_selection'] = v3_info
                # Private: copied onto the route trace so later turns show this turn as in training.
                result_metrics['_v3_view'] = turn_view(plan3)
            if adapter_id is not None:
                result_metrics['adapter_confirmed'] = True
                result_metrics['adapter_scale'] = 1.0
            progress('ROUTER_READY', 'Đã xác định yêu cầu, đang chuẩn bị xử lý.')
            return route, result_metrics
    raise failure("PLAN", attempts[-1]["reason"])
