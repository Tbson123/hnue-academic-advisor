"""One bounded retry for a temporary Gemini service failure.

Retried: 503 UNAVAILABLE, 500 INTERNAL, 504 DEADLINE_EXCEEDED (server-side, usually gone on the next call).
Never retried: 429/RESOURCE_EXHAUSTED (quota: a retry spends more and fails again), 4xx, schema errors.
The caller's own timeout still bounds the whole call including the wait.
"""
import asyncio

TRANSIENT_CODES = {500, 503, 504}


async def invoke_with_transient_retry(invoker, messages):
    try:
        return await invoker.ainvoke(messages)
    except Exception as exc:
        if getattr(exc, 'code', None) not in TRANSIENT_CODES:
            raise
    await asyncio.sleep(0.5)
    return await invoker.ainvoke(messages)
