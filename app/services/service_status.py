"""What the interface should warn about before someone asks: is document search up, is today's AI budget left?"""
from __future__ import annotations

import threading
import time
from http.client import HTTPException
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.chat_usage import budget_state

CACHE_SECONDS = 20
PROBE_TIMEOUT_SECONDS = 2

_lock = threading.Lock()
_cached: tuple[float, dict] | None = None


def _document_search_available(settings) -> bool:
    """The embedding/reranker service answers its health check. No remote service configured means nothing to wait on."""
    url = getattr(settings, "knowledge_inference_url", None)
    if not url:
        return True
    token_file = getattr(settings, "knowledge_inference_token_file", None)
    try:
        token = token_file.read_text().strip() if token_file else ""
        request = Request(url.rstrip("/") + "/health", headers={"Authorization": "Bearer " + token})
        # Same private tunnel as the real calls: never through a system proxy.
        with build_opener(ProxyHandler({})).open(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
            return response.status == 200
    except (URLError, HTTPException, OSError, ValueError):
        return False


def service_status(db: Session) -> dict:
    global _cached
    with _lock:
        now = time.monotonic()
        if _cached is None or now >= _cached[0]:
            budget = budget_state(db)
            _cached = (now + CACHE_SECONDS, {
                "document_search_available": _document_search_available(get_settings()),
                "ai_budget_exhausted": budget["exhausted"],
                "ai_budget_resets_at": budget["resets_at"] if budget["exhausted"] else None,
            })
        return dict(_cached[1])


def reset_service_status() -> None:
    global _cached
    with _lock:
        _cached = None
