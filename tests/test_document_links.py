from copy import deepcopy
from time import perf_counter

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from tests.test_document_repair import audit, synthesis_app
from tests.test_document_synthesis import trace


def use_source(monkeypatch, text):
    original = trace(text)

    def execute(**kwargs):
        item = deepcopy(original) | dict(call_id=kwargs['call_id'], arguments=kwargs['arguments'],
            request_id=kwargs['request_id'])
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item

    monkeypatch.setattr(advisor, 'execute_tool', execute)


ROUTE = dict(intent='BUSINESS', search_requests=[dict(query='địa chỉ đăng ký mới', search_intent='LINK')],
    presentation='TEXT')


@pytest.mark.asyncio
@pytest.mark.parametrize('target', ['https://portal.example.edu/register?term=1',
    'https://services.example.edu/reservation?term=2'])
async def test_selected_link_is_copied_exactly_from_source_without_a_prose_point(synthesis_app, monkeypatch, target):
    run, calls, _ = synthesis_app
    use_source(monkeypatch, 'Hướng dẫn: [Hướng dẫn](https://guide.example.edu/help). '
        f'Cổng đăng ký mới: [Đăng ký tại đây]({target}).')
    response = await run(dict(link_ids=['S1-P1-L2']), route=ROUTE, message='Gửi đúng địa chỉ đăng ký mới.',
        review=dict(checks=[], link_checks=[dict(link_id='S1-P1-L2', supported=True, reason='Đoạn nguồn chỉ rõ cổng đăng ký.')]))
    assert len(calls) == 2
    assert any(s.items == [target] for s in response.sections)
    assert not any('https://guide.example.edu/help' in s.items for s in response.sections)
    assert any('https://dtdh.hnue.edu.vn/1014/123' in s.items for s in response.sections)
    assert audit(response)['source_ids'] == ['S1']
    assert not response.summary
    assert next(t['output'] for t in response.tool_calls if t['name']=='__document_rag_graph__')['status']=='SUFFICIENT'


@pytest.mark.asyncio
@pytest.mark.parametrize('review', [dict(checks=[]),
    dict(checks=[], link_checks=[dict(link_id='S99-P1-L1', supported=True, reason='Sai ID.')]),
    dict(checks=[], link_checks=[dict(link_id='S1-P1-L1', supported=True, reason='Lặp ID.')]*2),
    dict(checks=[], link_checks=[dict(link_id='S1-P1-L1', supported='true', reason='Sai kiểu.')])])
async def test_missing_or_invalid_link_review_cannot_approve_selection(synthesis_app, monkeypatch, review):
    run, _, _ = synthesis_app
    use_source(monkeypatch, 'Đăng ký tại [cổng](https://portal.example.edu/apply).')
    response = await run(dict(link_ids=['S1-P1-L1']), route=ROUTE, review=review)
    output = next(t['output'] for t in response.tool_calls if t['name']=='__document_synthesis__')
    assert output['status']=='REJECTED'
    assert not any(s.title=='Liên kết trong tài liệu' for s in response.sections)


@pytest.mark.asyncio
async def test_judge_can_reject_guide_or_withdrawn_link_without_serving_it(synthesis_app, monkeypatch):
    run, _, _ = synthesis_app
    use_source(monkeypatch, 'Cổng cũ không còn sử dụng: [cổng cũ](https://old.example.edu/apply).')
    response = await run(dict(link_ids=['S1-P1-L1']), route=ROUTE,
        review=dict(checks=[], link_checks=[dict(link_id='S1-P1-L1', supported=False, reason='Nguồn nói cổng đã ngừng sử dụng.')]))
    assert not any(s.title=='Liên kết trong tài liệu' for s in response.sections)
    assert any('Liên kết phù hợp với yêu cầu' in s.items for s in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize('link_id', ['S9-P9-L9', 'https://invented.example.edu/apply'])
async def test_model_cannot_invent_a_destination_or_select_links_for_content_only(synthesis_app, monkeypatch, link_id):
    run, calls, _ = synthesis_app
    use_source(monkeypatch, 'Đăng ký tại [cổng](https://portal.example.edu/apply).')
    response = await run(dict(link_ids=[link_id]), route=ROUTE)
    assert len(calls)==1
    assert not any('invented.example.edu' in str(s.model_dump()) for s in response.sections)
    assert next(t['output'] for t in response.tool_calls if t['name']=='__document_synthesis__')['status']=='REJECTED'


@pytest.mark.asyncio
async def test_content_question_does_not_allow_unsolicited_link_selection(synthesis_app, monkeypatch):
    run, calls, _ = synthesis_app
    use_source(monkeypatch, 'Thông tin có [liên kết](https://campus.example.edu/apply).')
    response=await run(dict(link_ids=['S1-P1-L1']), route=dict(intent='BUSINESS'))
    assert len(calls)==1
    assert not any(s.title=='Liên kết trong tài liệu' for s in response.sections)


def test_registry_excludes_unsafe_urls_and_preserves_literal_query():
    from app.services.document_synthesis import collect_links
    sources=[dict(id='S1',paragraphs=[dict(id='P1',text='[cổng](https://campus.example.edu/apply?q=a%2Fb&term=2) '
        '[không an toàn](https://name:password@example.edu/apply)')])]
    links=collect_links(sources)
    assert [s['url'] for s in links]==['https://campus.example.edu/apply?q=a%2Fb&term=2']


def test_reviewed_metadata_labels_do_not_prove_a_destination():
    from app.services.document_synthesis import collect_links
    assert collect_links([dict(id='S1',paragraphs=[dict(id='M1',
        text='[Đăng ký](https://metadata.example.edu/apply)')])])==[]


@pytest.mark.asyncio
async def test_link_only_answer_is_complete_and_never_triggers_retrieval():
    from app.services.document_synthesis import DocumentAnswer
    from app.services.document_rag_graph import run_document_rag
    source=dict(id='S1', title='Nguồn', source_url='https://source.example.edu/article',
        paragraphs=[dict(id='P1',text='[Cổng mới](https://campus.example.edu/apply)')],
        chunk_id='test',tool_call_id='source',reference=dict(version_id=1,chunk_id='test',
            source_url='https://source.example.edu/article',title='Nguồn'),has_images=False)
    async def compose(sources):
        return DocumentAnswer(link_ids=['S1-P1-L1'])
    async def retrieve():
        raise AssertionError('Context already contains the requested destination')
    result=await run_document_rag([source],compose,retrieve,allow_retry=True,
        deadline=perf_counter()+5,retrieval_deadline=perf_counter()+5)
    assert result['decision']=='SUFFICIENT' and result['retries']==0
