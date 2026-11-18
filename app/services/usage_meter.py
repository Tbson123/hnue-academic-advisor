"""Count Gemini tokens for the chat turn that is running, without touching each call site.

LangChain adds the handler held by ``usage_meter_var`` to every run started inside ``meter_scope()``
(the same mechanism as ``get_openai_callback``), so planner, finalizer, judge and summary calls are all
metered. Only ``usage_metadata`` reported by the model is counted; nothing is estimated.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.tracers.context import register_configure_hook


class UsageMeter(BaseCallbackHandler):
    run_inline = True
    raise_error = False

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def input_tokens(self) -> int:
        return sum(call["input_tokens"] for call in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(call["output_tokens"] for call in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(call["total_tokens"] for call in self.calls)

    def by_model(self) -> dict[str, dict[str, int]]:
        models: dict[str, dict[str, int]] = {}
        for call in self.calls:
            row = models.setdefault(call["model"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
            row["calls"] += 1
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                row[key] += call[key]
        return models

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if not usage:
                    continue
                metadata = getattr(message, "response_metadata", None) or {}
                model = str(metadata.get("model_name") or (response.llm_output or {}).get("model_name") or "unknown")
                input_tokens = int(usage.get("input_tokens") or 0)
                output_tokens = int(usage.get("output_tokens") or 0)
                self.calls.append({
                    "model": model,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
                })


usage_meter_var: ContextVar[UsageMeter | None] = ContextVar("hnue_usage_meter", default=None)
register_configure_hook(usage_meter_var, inheritable=True)


@contextmanager
def meter_scope():
    """Every LangChain model call made inside this block adds to the yielded meter."""
    meter = UsageMeter()
    token = usage_meter_var.set(meter)
    try:
        yield meter
    finally:
        usage_meter_var.reset(token)
