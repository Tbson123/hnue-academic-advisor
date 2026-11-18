import asyncio
from copy import deepcopy
import inspect
import json
from time import perf_counter

import pytest

from app.agents import advisor
from app.agents.session_store import session_store
from tests.test_document_repair import audit, point, synthesis_app
from tests.test_document_synthesis import trace


def setup_revision(monkeypatch, calls, result):
    import langchain_google_genai as sdk
    original=sdk.ChatGoogleGenerativeAI
    class Model(original):
        def with_structured_output(self, schema, **kwargs):
            if schema.__name__!='DocumentRevisions':
                return super().with_structured_output(schema, **kwargs)
            assert kwargs['method']=='json_schema'
            class Invoker:
                async def ainvoke(self, messages):
                    calls.append(messages)
                    output=result(messages) if callable(result) else result
                    if inspect.isawaitable(output):output=await output
                    if isinstance(output, BaseException):raise output
                    return deepcopy(output)
            return Invoker()
    monkeypatch.setattr(sdk,'ChatGoogleGenerativeAI',Model)


def use_source(monkeypatch):
    original=trace('Tiếp nhận lúc 14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.\n\nSinh viên nộp tại Văn phòng khoa.')
    def execute(**kwargs):
        item=deepcopy(original)|dict(call_id=kwargs['call_id'],request_id=kwargs['request_id'],arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'],item)
        return item['output'],item
    monkeypatch.setattr(advisor,'execute_tool',execute)


INITIAL=dict(points=[point(question='Lịch tiếp nhận',content='Tiếp nhận vào các buổi sáng.'),
    point(question='Nơi nộp',content='Sinh viên nộp tại Văn phòng khoa.',paragraph_ids=['P2'])])
REVISION=dict(points=[point(point_index=0,question='Nhãn mới không được dùng',
    content='Tiếp nhận lúc 14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.')])
MESSAGE='Tóm tắt lịch tiếp nhận và nơi nộp: https://dtdh.hnue.edu.vn/1014/123'
ROUTE=dict(intent='BUSINESS',search_queries=['Thủ tục tiếp nhận'],source_mode='OVERVIEW',
    source_urls=['https://dtdh.hnue.edu.vn/1014/123'],presentation='TEXT')


def reviews(*, second_supported=True, malformed_second=False, source='S1'):
    count=0
    def review(messages):
        nonlocal count
        count+=1
        if count>1 and malformed_second:return dict(checks=[])
        return dict(checks=[dict(point_index=0,supported=(count>1 and second_supported),
            reason='Nguồn P1 ghi lúc 14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.',
            revision_source_ids=[source] if count==1 else []),
            dict(point_index=1,supported=True,reason='Nguồn P2 nêu đúng nơi nộp.')])
    return review


@pytest.mark.asyncio
async def test_source_backed_rejection_is_revised_then_rechecked_and_other_point_kept(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);setup_revision(monkeypatch,calls,REVISION)
    response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert len(calls)==4,(response.status,response.summary,[(t['name'],t.get('error'),t.get('output') if t['name'].startswith('__document') else None) for t in response.tool_calls])
    assert any(s.title=='Lịch tiếp nhận' and '14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.' in s.content for s in response.sections)
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)
    assert not any('Nhãn mới' in s.title or 'các buổi sáng' in s.content for s in response.sections)
    payload=json.loads(calls[-1][-1].content)
    assert payload['draft']['points'][1]['content']==INITIAL['points'][1]['content']
    assert audit(response)['semantic_revision']['status']=='REPAIRED'


@pytest.mark.asyncio
async def test_rejected_revision_cannot_be_served_and_is_not_revised_again(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);setup_revision(monkeypatch,calls,REVISION)
    response=await run(INITIAL,review=reviews(second_supported=False),route=ROUTE,message=MESSAGE)
    assert len(calls)==4
    assert not any('14h30' in s.content for s in response.sections)
    assert any('Lịch tiếp nhận' in s.items for s in response.sections)
    assert audit(response)['semantic_revision']['status']=='REJECTED'


@pytest.mark.asyncio
@pytest.mark.parametrize('change',[dict(point_index=1),dict(content='Tiếp nhận lúc 99h99.'),
    dict(content='Đăng ký tại https://invented.example.edu'),dict(source_id='S9')])
async def test_revision_cannot_touch_accepted_point_or_invent_evidence(synthesis_app,monkeypatch,change):
    run,calls,_=synthesis_app;use_source(monkeypatch)
    proposed=deepcopy(REVISION);proposed['points'][0].update(change);setup_revision(monkeypatch,calls,proposed)
    response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert len(calls)==3
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)
    assert not any('99h99' in s.content or 'invented.example.edu' in s.content for s in response.sections)
    assert audit(response)['semantic_revision']['status']=='FAILED'


@pytest.mark.asyncio
async def test_invalid_second_review_keeps_only_previously_checked_answer(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);setup_revision(monkeypatch,calls,REVISION)
    response=await run(INITIAL,review=reviews(malformed_second=True),route=ROUTE,message=MESSAGE)
    assert len(calls)==4
    assert not any('14h30' in s.content for s in response.sections)
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)
    assert audit(response)['semantic_revision']['status']=='FAILED'


@pytest.mark.asyncio
async def test_unmodified_rejection_cannot_be_approved_by_fixing_a_different_point(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);setup_revision(monkeypatch,calls,REVISION)
    initial=deepcopy(INITIAL)
    initial['points'].append(point(question='Điều kiện phê duyệt',content='Mọi hồ sơ được duyệt tự động.'))
    count=0
    def review(messages):
        nonlocal count
        count+=1
        return dict(checks=[dict(point_index=0,supported=count>1,reason='Sửa đúng giờ theo P1.',revision_source_ids=['S1']if count==1 else []),
            dict(point_index=1,supported=True,reason='P2 nêu nơi nộp.'),
            dict(point_index=2,supported=count>1,reason='Bản nháp không có nguồn cho duyệt tự động.')])
    response=await run(initial,review=review,route=ROUTE,message=MESSAGE+' và điều kiện phê duyệt')
    assert len(calls)==4
    assert not any('Mọi hồ sơ được duyệt tự động.' in s.content for s in response.sections)
    assert any('Điều kiện phê duyệt' in s.items for s in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind',['image','link'])
async def test_first_negative_asset_check_cannot_be_reversed_by_prose_revision(synthesis_app,monkeypatch,kind):
    run,calls,_=synthesis_app;setup_revision(monkeypatch,calls,REVISION)
    original=trace('Tiếp nhận lúc 14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.\n\nSinh viên nộp tại Văn phòng khoa. '
        'Cổng cũ không còn dùng: [Cổng cũ](https://old.example.edu).')
    if kind=='image':
        metadata=original['output']['reference_links'][0]['metadata']
        metadata['retrieval_selection']={'strategy':'ranked-form-candidate','search_intent':'PREVIEW'}
        metadata['reviewed_source']={'table_preview':dict(table_id='candidate',title='Ảnh nguồn',
            images=[dict(url='/api/knowledge/assets/'+'a'*64+'.png',pdf_page=1,role='TABLE_AND_CAPTION')])}
    def execute(**kwargs):
        item=deepcopy(original)|dict(call_id=kwargs['call_id'],request_id=kwargs['request_id'],arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'],item);return item['output'],item
    monkeypatch.setattr(advisor,'execute_tool',execute)
    initial=deepcopy(INITIAL);initial['image_source_ids'if kind=='image'else'link_ids']=['S1'if kind=='image'else'S1-P2-L1']
    route={k:v for k,v in ROUTE.items()if k!='search_queries'}
    route.update(source_mode='SEARCH',presentation='IMAGES'if kind=='image'else'TEXT',
        search_requests=[dict(query='Thủ tục và nguồn kèm theo',search_intent='LINK'if kind=='link'else'PREVIEW')])
    count=0
    def review(messages):
        nonlocal count
        count+=1
        result=dict(checks=[dict(point_index=0,supported=count>1,reason='Sửa đúng giờ theo P1.',revision_source_ids=['S1']if count==1 else []),
            dict(point_index=1,supported=True,reason='P2 nêu nơi nộp.')])
        result['image_checks'if kind=='image'else'link_checks']=[dict(**({'source_id':'S1'}if kind=='image'else{'link_id':'S1-P2-L1'}),
            supported=count>1,reason='Tài nguyên này đã bị từ chối ở lượt đầu.')]
        return result
    response=await run(initial,review=review,route=route,message=MESSAGE+' và nguồn kèm theo')
    assert len(calls)==4,(response.summary,[(t['name'],t.get('output'))for t in response.tool_calls if t['name']=='__document_synthesis__'])
    if kind=='image':assert audit(response)['image_source_ids']==[]
    else:assert not any(s.title=='Liên kết trong tài liệu'for s in response.sections)


@pytest.mark.asyncio
async def test_unknown_revision_source_fails_before_any_rewrite_call(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch)
    setup_revision(monkeypatch,calls,AssertionError('Must not run'))
    response=await run(INITIAL,review=reviews(source='S999'),route=ROUTE,message=MESSAGE)
    assert len(calls)==2
    output=next(t['output']for t in response.tool_calls if t['name']=='__document_synthesis__')
    assert output['status']=='REJECTED' and output['reason']=='INVALID_REVISION_SOURCE'


@pytest.mark.asyncio
async def test_no_rewrite_when_review_cannot_identify_supporting_source(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch)
    setup_revision(monkeypatch,calls,AssertionError('No source-backed revision available'))
    def review(messages):
        result=reviews()(messages)
        result['checks'][0]['revision_source_ids']=[]
        return result
    response=await run(INITIAL,review=review,route=ROUTE,message=MESSAGE)
    assert len(calls)==2 and 'semantic_revision' not in audit(response)
    assert any('Lịch tiếp nhận' in s.items for s in response.sections)


@pytest.mark.asyncio
async def test_empty_revision_keeps_verified_points_without_second_judge(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);setup_revision(monkeypatch,calls,dict(points=[]))
    response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert len(calls)==3 and audit(response)['semantic_revision']['status']=='NO_CHANGE'
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize('error',['429 quota','403 permission denied'])
async def test_terminal_revision_failure_stops_without_additional_model_calls(synthesis_app,monkeypatch,error):
    run,calls,_=synthesis_app;use_source(monkeypatch)
    setup_revision(monkeypatch,calls,RuntimeError(error))
    response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert len(calls)==3
    output=next(t['output']for t in response.tool_calls if t['name']=='__document_synthesis__')
    assert output['status']=='REJECTED' and output['semantic_revision']['status']=='FAILED'


@pytest.mark.asyncio
async def test_transient_revision_failure_preserves_previously_verified_part(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch)
    setup_revision(monkeypatch,calls,RuntimeError('503 service unavailable'))
    response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert len(calls)==3 and audit(response)['semantic_revision']['status']=='FAILED'
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)
    assert any('Lịch tiếp nhận' in s.items for s in response.sections)


@pytest.mark.asyncio
async def test_one_revision_limit_survives_later_retrieval_round(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app
    setup_revision(monkeypatch,calls,REVISION)
    original=trace('Tiếp nhận lúc 14h30 thứ Ba hằng tuần, trừ ngày nghỉ lễ.\n\nSinh viên nộp tại Văn phòng khoa.')
    extra=trace('Thông tin bổ sung: chỉ xét hồ sơ có giấy xác nhận.');extra['output']['reference_links'][0]['chunk_id']='new-context'
    searches=[]
    def execute(**kwargs):
        retry=kwargs.get('document_retry',False);searches.append(retry)
        item=deepcopy(extra if retry else original)|dict(call_id=kwargs['call_id'],request_id=kwargs['request_id'],arguments=kwargs['arguments'])
        session_store.add_trace(kwargs['session_id'],item);return item['output'],item
    monkeypatch.setattr(advisor,'execute_tool',execute)
    first=deepcopy(INITIAL);first['unanswered']=['Điều kiện tiếp nhận']
    second=dict(points=[point(question='Lịch tiếp nhận',content=REVISION['points'][0]['content']),
        deepcopy(INITIAL['points'][1]),point(question='Điều kiện tiếp nhận',content='Tất cả hồ sơ tự động được duyệt.',source_id='S2')])
    count=0
    def review(messages):
        nonlocal count
        count+=1
        if count<3:return reviews() (messages) if count==1 else dict(checks=[dict(point_index=i,supported=True,reason='Đã kiểm nguồn.')for i in range(2)])
        return dict(checks=[dict(point_index=0,supported=True,reason='P1 giữ đúng lịch.'),
            dict(point_index=1,supported=True,reason='P2 giữ đúng nơi nộp.'),
            dict(point_index=2,supported=False,reason='S2 chỉ xét hồ sơ có giấy xác nhận.',revision_source_ids=['S2'])])
    response=await run(first,second,review=review,message='Lịch tiếp nhận, nơi nộp và điều kiện tiếp nhận hồ sơ?')
    assert searches==[False,True] and len(calls)==6
    assert audit(response)['semantic_revision']['attempts']==1
    assert not any('Tất cả hồ sơ tự động' in s.content for s in response.sections)
    assert any('Điều kiện tiếp nhận' in s.items for s in response.sections)


@pytest.mark.asyncio
async def test_rewrite_shares_existing_deadline_and_cancels_inflight_call(synthesis_app,monkeypatch):
    run,calls,config=synthesis_app;use_source(monkeypatch)
    config.gemini_final_timeout_seconds=.12
    stopped=asyncio.Event()
    async def blocked(messages):
        try:await asyncio.Event().wait()
        finally:stopped.set()
    setup_revision(monkeypatch,calls,blocked)
    started=perf_counter();response=await run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE)
    assert perf_counter()-started<.5 and stopped.is_set() and len(calls)==3
    assert any(s.content=='Theo nguồn đã lưu: Sinh viên nộp tại Văn phòng khoa.' for s in response.sections)
    assert audit(response)['semantic_revision']['status']=='TIMEOUT'


@pytest.mark.asyncio
async def test_user_cancellation_during_rewrite_propagates(synthesis_app,monkeypatch):
    run,calls,_=synthesis_app;use_source(monkeypatch);entered,stopped=asyncio.Event(),asyncio.Event()
    async def blocked(messages):
        entered.set()
        try:await asyncio.Event().wait()
        finally:stopped.set()
    setup_revision(monkeypatch,calls,blocked)
    task=asyncio.create_task(run(INITIAL,review=reviews(),route=ROUTE,message=MESSAGE))
    await asyncio.wait_for(entered.wait(),1);task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert stopped.is_set() and len(calls)==3
