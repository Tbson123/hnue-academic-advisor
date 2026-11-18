"""Server-derived conversation state; never infer that a user's goal is fulfilled."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
import unicodedata

_RESPONSE_STATUSES = frozenset({
    'OK', 'UNKNOWN', 'NEEDS_INPUT', 'NEEDS_CONFIRMATION', 'ERROR',
    'AI_UNAVAILABLE', 'CANCELLED',
})


def visible_turn_state(payload: dict) -> dict | None:
    """Retain only real response outcome, including on repeated history projection.

    A stored response was delivered, but its status does not prove semantic task
    completion. In particular, a source warning must not become a pending question.
    No model trace, credential, action token or inferred intent is copied here.
    """
    status = payload.get('status')
    if not isinstance(status, str) or status not in _RESPONSE_STATUSES:
        prior = payload.get('turn_state')
        status = prior.get('response_status') if isinstance(prior, dict) else None
    if not isinstance(status, str) or status not in _RESPONSE_STATUSES:
        return None
    return {'response_status': status, 'reply_delivered': True,
            'task_fulfilment': 'NOT_INFERRED'}


@dataclass
class HistoryRecall:
    history: list[dict]
    note: dict | None
    metrics: dict


def _terms(text: str) -> Counter:
    text = unicodedata.normalize('NFKD', text.casefold().replace('đ', 'd'))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return Counter(t for t in re.findall(r'[^\W_]+', text) if len(t) >= 2)


def attach_recall(history: list[dict], note: dict, budget: int) -> list[dict] | None:
    """Fit a candidate note without cutting messages or losing the last three pairs."""
    from app.services.conversation_memory import estimate_token_upper_bound
    from app.services.conversation_routing import BudgetedHistory
    prefix, recent = [], []
    for item in history:
        content = item.get('content')
        is_note = (isinstance(content, dict) and content.get('memory_kind')) or (
            item.get('role') == 'assistant' and 'sequence' not in item)
        (prefix if is_note else recent).append(item)
    chosen = [*prefix, note, *recent]
    while estimate_token_upper_bound(chosen) > budget and len(recent) > 6:
        if recent[0].get('role') != 'user' or recent[1].get('role') != 'assistant':
            return None
        recent = recent[2:]
        chosen = [*prefix, note, *recent]
    return BudgetedHistory(chosen) if estimate_token_upper_bound(chosen) <= budget else None


def recall_history(snapshot: dict, history: list[dict], message: str, *,
                   clarification_requests: list[str], expected_revision: int,
                   budget: int = 6000) -> HistoryRecall:
    """Retrieve candidate old exchanges, never choose a document or infer a task.

    Called only after validated router clarifications and omitted history. Lexical
    scores suggest original records; the router must still resolve or ask again.
    The caller obtains this snapshot through the owner-scoped session store and
    rechecks its revision immediately before rerouting. Nothing is persisted here.
    """
    from app.services.conversation_memory import estimate_token_upper_bound
    from app.services.conversation_routing import compact_context
    def result(status, *, note=None, selected=None, chosen=None):
        return HistoryRecall(history if chosen is None else chosen, note,
            {'status': status, 'reroutes': 0,
             'references': selected or [], 'history_revision': expected_revision})
    if snapshot['history_revision'] != expected_revision:
        return result('STALE')
    if not clarification_requests:
        return result('NOT_REQUESTED')
    visible = [item['sequence'] for item in history if type(item.get('sequence')) is int]
    if not visible:
        return result('NO_VISIBLE_BOUNDARY')
    cutoff = min(visible)
    records = snapshot['messages']
    candidates = []
    for left, right in zip(records[::2], records[1::2]):
        if (right['sequence'] >= cutoff or left['role'] != 'user' or right['role'] != 'assistant'
                or right['sequence'] != left['sequence'] + 1):
            continue
        pair = compact_context([dict(role=x['role'], content=x['content'], sequence=x['sequence'])
                                for x in (left, right)], recent_limit=None)
        text = json.dumps(pair, ensure_ascii=False)
        candidates.append((left, right, pair, _terms(text)))
    if not candidates:
        return result('NO_OLDER_EXCHANGES')
    query = _terms(message + '\n' + '\n'.join(clarification_requests))
    if not query:
        return result('NO_MATCH')
    df = Counter(t for *_, terms in candidates for t in terms)
    def weight(term):
        return 1 + math.log((len(candidates) + 1) / (df[term] + 1))
    query_weights = {t: (1 + math.log(n)) * weight(t) for t, n in query.items()}
    query_norm = math.sqrt(sum(w*w for w in query_weights.values()))
    ranked = []
    for left, right, pair, terms in candidates:
        weights = {t: (1 + math.log(n)) * weight(t) for t, n in terms.items()}
        denominator = query_norm * math.sqrt(sum(w*w for w in weights.values()))
        similarity = sum(w * weights.get(t, 0) for t, w in query_weights.items()) / denominator if denominator else 0
        if similarity >= 0.25:
            ranked.append((similarity, left, right, pair))
    ranked.sort(key=lambda item: (-item[0], item[1]['sequence']))
    exchanges, references, urls, accepted_note, chosen = [], [], [], None, None
    for _, left, right, pair in ranked:
        proposed = exchanges + [{'messages': pair}]
        proposed_urls = list(dict.fromkeys([*urls, *left['source_urls'], *right['source_urls']]))[:8]
        note = {'role': 'assistant', 'content': {
            'memory_kind': 'history_recall',
            'summary': json.dumps({'kind': 'CANDIDATE_ORIGINAL_EXCHANGES',
                                  'selection': 'NOT_SELECTED', 'exchanges': proposed}, ensure_ascii=False),
            'source_urls': proposed_urls,
        }}
        if estimate_token_upper_bound(note) > min(2400, budget // 2):
            continue
        chosen = attach_recall(history, note, budget)
        if chosen is None:
            continue
        exchanges, urls = proposed, proposed_urls
        accepted_note = note
        references.extend({'sequence': x['sequence'], 'content_hash': x['content_hash']} for x in (left, right))
        if len(exchanges) == 2:
            break
    if not exchanges:
        return result('NO_MATCH_OR_BUDGET')
    # Refit the last accepted note: a later oversized candidate may have been rejected.
    return result('READY', note=accepted_note, selected=references,
                  chosen=attach_recall(history, accepted_note, budget))


async def guard_context_route(route, metrics: dict, *, probe_current):
    """Detect a context-sensitive mode disagreement; never decide which model is right.

    The app supplies a bounded, current-message-only Qwen probe. Disagreement or an
    unavailable check requires the existing Gemini router to reread the real input.
    Same mode is merely a diagnostic, not semantic validation of query or scope.
    """
    from app.services.local_router import LocalRouterFailure
    original_attempts = metrics['attempts']
    public_plan = route.model_dump(mode='json', exclude={'reply'})
    try:
        fresh, fresh_metrics = await probe_current()
    except LocalRouterFailure as exc:
        combined = {**metrics, 'attempts': original_attempts + exc.metrics['attempts'],
                    'context_guard': {'status': 'CHECK_UNAVAILABLE', 'reason': exc.reason}}
        combined.pop('_clarifications', None)
        raise LocalRouterFailure('CONTEXT_REVIEW', 'CONTEXT_CHECK_UNAVAILABLE', [], [], combined) from None
    combined = {**metrics, 'attempts': original_attempts + fresh_metrics['attempts'],
                'duration_ms': metrics['duration_ms'] + fresh_metrics['duration_ms'],
                'context_guard': {'status': 'SAME_MODE', 'current_only_intent': fresh.intent,
                                  'probe_attempts': fresh_metrics['attempts']}}
    if fresh.intent != route.intent:
        combined['context_guard']['status'] = 'MODE_DISAGREEMENT'
        combined.pop('_clarifications', None)
        raise LocalRouterFailure('CONTEXT_REVIEW', 'ROUTE_CONTEXT_DISAGREEMENT', [],
            [{'reason': 'MODE_DISAGREEMENT', 'history_route': public_plan,
              'current_only_intent': fresh.intent}], combined)
    return combined
