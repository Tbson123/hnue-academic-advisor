"""One bounded source-retrieval retry for incomplete document answers."""
from __future__ import annotations

import asyncio
from time import perf_counter
from typing import Awaitable, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.services.document_synthesis import DocumentAnswer, collect_links, render_answer


class _DocumentState(TypedDict, total=False):
    sources: list[dict]
    pending_sources: list[dict]
    draft: DocumentAnswer
    retries: int
    decision: str
    events: list[str]
    stopped: bool


def _identities(sources):
    return {(s['reference']['version_id'], s['chunk_id']) for s in sources}


async def run_document_rag(sources: list[dict],
        compose: Callable[[list[dict]], Awaitable[DocumentAnswer]],
        retrieve: Callable[[], Awaitable[list[dict]]], *,
        allow_retry: bool, deadline: float, retrieval_deadline: float) -> dict:
    """Assess the draft's unanswered intents, retrieve at most once, then stop.

    The caller owns scoped, read-only retrieval and citation verification. A retry
    draft replaces the old one only after successful composition, so source IDs
    from the old draft can never be rebound to a newly ordered context.
    """
    async def write(state):
        selected = state.get('pending_sources') or state['sources']
        try:
            draft = DocumentAnswer.model_validate(await asyncio.wait_for(
                compose(selected), timeout=max(0, deadline - perf_counter())))
        except Exception as exc:
            if not state.get('draft'):
                raise
            return dict(pending_sources=[], stopped=True, decision='RETRY_SYNTHESIS_FAILED',
                events=[*state['events'], 'compose_error:' + type(exc).__name__])
        return dict(sources=selected, pending_sources=[], draft=draft,
            events=[*state['events'], 'compose'])

    def assess(state):
        draft = state['draft']
        try:
            render_answer(draft, state['sources'])
            invalid_binding = False
        except ValueError:
            invalid_binding = True
        incomplete = bool(invalid_binding or draft.unanswered or not (draft.points or draft.image_source_ids or draft.link_ids))
        decision = ('NEEDS_INPUT' if draft.clarifications and not invalid_binding else
            'SUFFICIENT' if not incomplete else
            'RETRY_LIMIT' if state['retries'] else
            'RETRY_DISABLED' if not allow_retry else
            'DEADLINE' if perf_counter() >= retrieval_deadline else 'RETRIEVE')
        return dict(decision=decision, events=[*state['events'], 'assess:' + decision])

    async def search(state):
        try:
            candidates = await asyncio.wait_for(retrieve(), timeout=max(0, retrieval_deadline - perf_counter()))
            if len(candidates) > 8 or sum(len(p['text']) for s in candidates for p in s['paragraphs']) > 24000:
                raise ValueError('Retry context exceeds source budget')
            # Keep valid evidence for the already answered part when a different
            # retrieval strategy offers a new pool. IDs switch only with the draft.
            cited = set()
            for point in state['draft'].points:
                try:
                    render_answer(DocumentAnswer(points=[point]), state['sources'])
                except ValueError:
                    continue
                cited.update(binding.source_id for binding in [point, *point.additional_sources])
            cited.update(s['id'] for s in state['sources']
                if s['id'] in state['draft'].image_source_ids and s['has_images'])
            cited.update(link['source_id'] for link in collect_links(state['sources'])
                if link['id'] in state['draft'].link_ids)
            ordered = [s for s in state['sources'] if s['id'] in cited] + candidates
            merged, seen, size = [], set(), 0
            for source in ordered:
                identity = (source['reference']['version_id'], source['chunk_id'])
                chars = sum(len(p['text']) for p in source['paragraphs'])
                if identity in seen or len(merged) == 8 or size + chars > 24000:
                    continue
                merged.append(dict(source, id=f'S{len(merged)+1}'))
                seen.add(identity)
                size += chars
            candidates = merged
            if not (_identities(candidates) - _identities(state['sources'])):
                return dict(retries=1, stopped=True, decision='NO_NEW_CONTEXT',
                    events=[*state['events'], 'retrieve:no_new_context'])
            return dict(retries=1, pending_sources=candidates, events=[*state['events'], 'retrieve'])
        except Exception as exc:
            return dict(retries=1, stopped=True, decision='RETRIEVAL_FAILED',
                events=[*state['events'], 'retrieve_error:' + type(exc).__name__])

    graph = StateGraph(_DocumentState)
    graph.add_node('compose', write)
    graph.add_node('assess', assess)
    graph.add_node('retrieve', search)
    graph.add_edge(START, 'compose')
    graph.add_conditional_edges('compose', lambda s: END if s.get('stopped') else 'assess')
    graph.add_conditional_edges('assess', lambda s: 'retrieve' if s['decision'] == 'RETRIEVE' else END)
    graph.add_conditional_edges('retrieve', lambda s: END if s.get('stopped') else 'compose')
    return await graph.compile().ainvoke(dict(sources=sources, retries=0, events=[], stopped=False),
        config={'recursion_limit': 8})
