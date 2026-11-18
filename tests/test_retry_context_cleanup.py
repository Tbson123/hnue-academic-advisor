import json
from copy import deepcopy

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from tests.test_document_repair import point, synthesis_app
from tests.test_document_synthesis import trace


@pytest.mark.parametrize('keep_supported', [False, True])
@pytest.mark.asyncio
async def test_retry_drops_uncited_old_candidates_without_truncating_fresh_results(
        synthesis_app, monkeypatch, keep_supported):
    run, calls, _ = synthesis_app
    old_texts = ['Thông tin đã có căn cứ.'] + ['Đoạn cũ ' + label + '.' for label in 'bcde']
    new_texts = ['Đoạn mới ' + label + '.' for label in 'abcd'] + ['Phần hướng dẫn mới cuối cùng.']
    searches = []

    def execute(**kwargs):
        retry = kwargs.get('document_retry', False)
        searches.append(retry)
        item = trace()
        prototype = item['output']['reference_links'][0]
        item['output']['reference_links'] = [
            dict(deepcopy(prototype), chunk_id=('new-' if retry else 'old-') + str(i), excerpt=text)
            for i, text in enumerate(new_texts if retry else old_texts)]
        item.update(call_id=kwargs['call_id'], request_id=kwargs['request_id'], arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item

    monkeypatch.setattr(advisor, 'execute_tool', execute)
    initial = {'points': [point('Phần đã rõ', old_texts[0])] if keep_supported else [],
               'unanswered': ['Phần hướng dẫn còn thiếu']}

    def finish(messages):
        sources = json.loads(messages[-1].content)['sources']
        bindings = {source['paragraphs'][0]['text']: source['id'] for source in sources}
        if new_texts[-1] not in bindings:
            return {'unanswered': ['Phần hướng dẫn còn thiếu']}
        points = [point('Phần hướng dẫn còn thiếu', new_texts[-1], source_id=bindings[new_texts[-1]])]
        if keep_supported:
            points.insert(0, point('Phần đã rõ', old_texts[0], source_id=bindings[old_texts[0]]))
        return {'points': points}

    response = await run(initial, finish, message='Cho em thông tin đã có và phần hướng dẫn còn thiếu?',
        route={'intent': 'BUSINESS', 'search_requests': [
            {'query': 'thông tin hồ sơ và hướng dẫn', 'search_intent': 'CONTENT'}], 'presentation': 'TEXT'})
    assert searches == [False, True]
    contexts = [json.loads(messages[-1].content)['sources'] for messages in calls
                if 'draft' not in json.loads(messages[-1].content)]
    assert len(contexts) == 2
    final_texts = [source['paragraphs'][0]['text'] for source in contexts[-1]]
    assert final_texts == ([old_texts[0]] if keep_supported else []) + new_texts
    assert all(text not in final_texts for text in old_texts[1:])
    assert any(new_texts[-1] in section.content for section in response.sections)
    if keep_supported:
        assert any(old_texts[0] in section.content for section in response.sections)
    graph = next(item['output'] for item in response.tool_calls if item['name'] == '__document_rag_graph__')
    assert graph['status'] == 'SUFFICIENT' and graph['retries'] == 1
