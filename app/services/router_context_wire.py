"""Serialize bound context without granting authority to URLs in prose.

The structured representation remains the default. The training representation is
an experimental adapter: only message/history/available_sources, role/content strings.
It removes selector metadata, not a rewrite or a semantic correction of old queries.
"""
from copy import deepcopy
import json

from app.services.conversation_routing import compact_context
from app.services.router_plan import available_sources


def training_history(records: list[dict]) -> list[dict]:
    """Preserve literal selected content/order; never emit a prior query as a fact."""
    result = []
    pending_query = None
    pending_sequence = None
    for row in records:
        content = row['content']
        original = row.get('original_text')
        if row['role'] == 'user':
            if pending_query is not None:
                result.append({'role': 'assistant', 'content': pending_query})
                pending_query = None
            if isinstance(original, str):
                result.append({'role': 'user', 'content': original})
                pending_query = json.dumps({'previous_query_reference': content}, ensure_ascii=False)
                pending_sequence = row.get('sequence') + 1 if type(row.get('sequence')) is int else None
            else:
                result.append({'role': 'user', 'content': content})
        else:
            text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            if pending_query is not None:
                if pending_sequence is not None and row.get('sequence') == pending_sequence:
                    text = pending_query + '\n' + text
                else:
                    result.append({'role': 'assistant', 'content': pending_query})
                pending_query = None
            result.append({'role': row['role'], 'content': text})
    if pending_query is not None:
        result.append({'role': 'assistant', 'content': pending_query})
    return result


def router_payload(message: str, history: list[dict], *, context_format: str = 'structured') -> dict:
    from app.services.qwen_context import SelectedHistory
    if context_format not in {'structured', 'training'}:
        raise ValueError('UNKNOWN_ROUTER_CONTEXT_FORMAT')
    selected = isinstance(history, SelectedHistory)
    # Selection has already applied the budget. Re-compaction loses list identity.
    context = deepcopy(list(history)) if selected else compact_context(history)
    if selected:
        urls = [item['url'] for item in available_sources(message, [])]
        urls.extend(source['url'] for source in history.selected_sources)
        sources = [{'index': index, 'url': url}
                   for index, url in enumerate(dict.fromkeys(urls), 1)]
    else:
        sources = available_sources(message, context)
    payload = {'message': message, 'history': context, 'available_sources': sources}
    if context_format == 'training':
        payload['history'] = training_history(context)
    elif selected and history.context_relations is not None:
        payload['context_relations'] = deepcopy(history.context_relations)
        source_indexes = {source['url']: source['index'] for source in sources}
        for relation in payload['context_relations']:
            if 'url' in relation:
                relation['source_index'] = source_indexes[relation['url']]
        payload['unresolved_context'] = history.unresolved_context
    elif selected and history.unresolved_context:
        payload['unresolved_context'] = True
    return payload
