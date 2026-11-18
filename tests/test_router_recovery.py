import asyncio
import importlib.util
from pathlib import Path

import httpx
import pytest

from app.services.chat_runs import ChatRunRegistry, report_progress
from app.services.local_router import route_local_conversation
from tests.test_local_router import response, transport, wire

spec=importlib.util.spec_from_file_location('router_guard',Path(__file__).parents[1]/'deploy/router_guard.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)


def test_three_failed_health_checks_only_after_startup_or_ready():
    watch=guard.Watchdog(0,startup_seconds=120)
    for now in [1,5,10]:assert watch.observe(6000,False,now) is None
    assert watch.observe(6000,True,15) is None
    assert watch.observe(6000,False,20) is None
    assert watch.observe(6000,False,25) is None
    assert watch.observe(6000,False,30)=='UNHEALTHY'


def test_healthy_check_resets_failure_streak_and_memory_cap_is_strict():
    watch=guard.Watchdog(0,startup_seconds=0)
    assert watch.observe(8192,False,1) is None
    assert watch.observe(8192,True,2) is None
    assert watch.health_failures==0
    assert watch.observe(8193,None,3)=='MEMORY_LIMIT'


def test_unknown_gpu_monitor_cannot_disable_the_limit():
    watch=guard.Watchdog(0)
    assert watch.observe(None,None,1) is None
    assert watch.observe(None,None,2) is None
    assert watch.observe(None,None,3)=='GPU_MONITOR_FAILURE'


@pytest.mark.asyncio
async def test_transient_503_can_recover_without_restart_and_emits_retry(monkeypatch,tmp_path):
    calls=[];updates=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(503) if len(calls)<3 else response(wire(reply='Mình đây.'))
    transport(monkeypatch,handler)
    token=tmp_path/'token';token.write_text('synthetic-token')
    route,metrics=await route_local_conversation('http://router.invalid','m','Chào bạn',[],1,token,on_progress=updates.append)
    assert route.reply=='Mình đây.' and metrics['attempts']==3
    assert any(u['phase']=='ROUTER_RETRY' and u['attempt']==3 for u in updates)


@pytest.mark.asyncio
async def test_progress_is_bound_to_owner_session_and_turn():
    registry=ChatRunRegistry();ready=asyncio.Event();finish=asyncio.Event()
    async def work(cancelled):
        report_progress('own',phase='ROUTER_RETRY',message='Đang thử lại Qwen — lần 2/3.',attempt=2,max_attempts=3)
        report_progress('other',phase='WRONG',message='Must not overwrite own progress')
        ready.set();await finish.wait();return 'done'
    job=asyncio.create_task(registry.run('own',7,'turn-a',work))
    try:
        await ready.wait()
        assert registry.progress('own',7,'turn-a')['attempt']==2
        assert registry.progress('own',8,'turn-a')=={'status':'IDLE','turn_id':'turn-a'}
        assert registry.progress('own',7,'turn-old')=={'status':'IDLE','turn_id':'turn-old'}
    finally:
        finish.set();await job
    assert registry.progress('own',7,'turn-a')['status']=='IDLE'
