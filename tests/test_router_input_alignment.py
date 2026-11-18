"""Desired generic input/provenance contracts; all messages here are invented."""
from copy import deepcopy
import json
import sys
from pathlib import Path

from app.services import qwen_context
from app.services.conversation_memory import message_record


def record_pair():
    return [message_record(41, 'user', 'Tôi hỏi học phần Âm nhạc, KHÔNG phải học phần Hội họa.'),
        message_record(42, 'assistant', {'status': 'UNKNOWN',
            'routing_queries': [{'query': 'Điều kiện học phần Hội họa', 'search_intent': 'CONTENT'}],
            'summary': 'PRIVATE_ANSWER_BODY', 'sections': [{'content': 'PRIVATE_SECTION'}],
            'citations': [{'document_title': 'Quy định học phần', 'source_url': 'https://example.org/music',
                           'excerpt': 'PRIVATE_EXCERPT'}]})]


def test_original_stays_available_when_prior_query_changes_meaning():
    history, _ = qwen_context.query_title_history(record_pair())
    assert history[0]['content'] == 'CONTENT: Điều kiện học phần Hội họa'
    assert history[0]['original_text'] == record_pair()[0]['content']
    reg = qwen_context.local_selection_input('Còn điều kiện học lại thì sao?', history)
    fields = {x['field_id']: x for x in reg['history_fields']}
    assert fields['m41.original_text']['value'] == record_pair()[0]['content']
    assert fields['m41.original_text']['basis'] == 'ORIGINAL_USER'
    assert not any(x in json.dumps(reg) for x in ['PRIVATE_ANSWER_BODY', 'PRIVATE_SECTION', 'PRIVATE_EXCERPT'])


def test_query_selection_carries_verbatim_same_record_origin_not_other_turns():
    history, _ = qwen_context.query_title_history(record_pair())
    reg = qwen_context.local_selection_input('Còn điều kiện học lại thì sao?', history)
    chosen, _ = qwen_context.bind_local_selection({'field_ids': ['m41.text'],
        'source_ids': [], 'need_older_history': False}, reg, budget=6000)
    assert len(chosen) == 1
    assert chosen[0]['content'] == history[0]['content']
    assert chosen[0]['original_text'] == record_pair()[0]['content']


def test_original_and_query_selection_order_cannot_overwrite_either_value():
    history, _ = qwen_context.query_title_history(record_pair())
    reg = qwen_context.local_selection_input('Còn điều kiện học lại thì sao?', history)
    before = deepcopy(reg)
    for keys in [['m41.text','m41.original_text'], ['m41.original_text','m41.text']]:
        chosen, _ = qwen_context.bind_local_selection({'field_ids': keys,
            'source_ids': [], 'need_older_history': False}, reg, budget=6000)
        assert chosen[0]['content'] == history[0]['content']
        assert chosen[0]['original_text'] == record_pair()[0]['content']
    assert reg == before


def test_training_payload_has_trained_wire_shape_and_no_extra_source_authority():
    from app.services.router_context_wire import router_payload
    selected = qwen_context.SelectedHistory([
        {'role': 'user', 'sequence': 41, 'content': 'CONTENT: Điều kiện học phần Hội họa',
         'original_text': record_pair()[0]['content']},
        {'role': 'assistant', 'sequence': 42, 'content': {'section_titles': ['Nguồn được hiển thị'],
            'source_urls': ['https://example.org/not-selected']}}],
        selected_sources=[{'url':'https://example.org/selected'}],
        context_relations=[{'reference_id':'m41.text', 'relation':'CONTINUE', 'record_id':'m41',
                           'sequence':41,'field':'text'}])
    before = deepcopy(selected)
    message = '  Tôi muốn biết điều kiện học lại.\n'
    payload = router_payload(message, selected, context_format='training')
    assert set(payload) == {'message','history','available_sources'}
    assert payload['message'] == message
    assert payload['history'][0] == {'role':'user','content':record_pair()[0]['content']}
    assert all(set(x)=={'role','content'} and isinstance(x['content'],str) for x in payload['history'])
    assert 'Điều kiện học phần Hội họa' in json.dumps(payload['history'],ensure_ascii=False)
    assert payload['available_sources']==[{'index':1,'url':'https://example.org/selected'}]
    assert selected == before


def test_original_only_selection_does_not_revive_unselected_old_query():
    history, _ = qwen_context.query_title_history(record_pair())
    registry = qwen_context.local_selection_input('Còn học lại thì sao?', history)
    chosen, metrics = qwen_context.bind_local_selection({'field_ids':['m41.original_text'],
        'source_ids':[], 'need_older_history':False}, registry, budget=6000)
    assert chosen == [{'role':'user','sequence':41,'content':record_pair()[0]['content']}]
    assert metrics['origin_references'] == []


def test_training_reference_cannot_merge_into_another_exchange():
    from app.services.router_context_wire import training_history
    rows = [{'role':'user','sequence':1,'content':'QUERY_FROM_FIRST','original_text':'ORIGINAL_FIRST'},
        {'role':'assistant','sequence':8,'content':{'catalog':{'page':3,'items':['SECOND_EXCHANGE']}}}]
    result = training_history(rows)
    assert len(result) == 3
    assert 'QUERY_FROM_FIRST' in result[1]['content']
    assert 'SECOND_EXCHANGE' not in result[1]['content']
    assert 'SECOND_EXCHANGE' in result[2]['content']
    assert 'QUERY_FROM_FIRST' not in result[2]['content']


def test_original_urls_do_not_expand_selected_source_authority():
    from app.services.router_context_wire import router_payload
    history = qwen_context.SelectedHistory([{'role':'user','sequence':17,'content':'old query',
        'original_text':'A literal old question https://example.org/not-selected'}])
    for fmt in ['training','structured']:
        payload = router_payload('https://example.org/current', history, context_format=fmt)
        assert payload['available_sources'] == [{'index':1,'url':'https://example.org/current'}]


def test_companion_original_is_budgeted_and_metrics_only_hash_it():
    history, _ = qwen_context.query_title_history(record_pair())
    registry = qwen_context.local_selection_input('Còn học lại thì sao?', history)
    import pytest
    with pytest.raises(ValueError, match='SELECTED_CONTEXT_TOO_LARGE'):
        qwen_context.bind_local_selection({'field_ids':['m41.text'], 'source_ids':[],
            'need_older_history':False}, registry, budget=1)
    _, metrics = qwen_context.bind_local_selection({'field_ids':['m41.text'], 'source_ids':[],
        'need_older_history':False}, registry, budget=6000)
    assert metrics['origin_references'][0]['field_id'] == 'm41.original_text'
    assert record_pair()[0]['content'] not in json.dumps(metrics, ensure_ascii=False)
