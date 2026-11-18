import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier, Lock
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.agents import academic_tools, advisor
from app.agents.planner_runtime import ExecutionPlan, PlanStep, PlannerExecutor, verify_execution
from app.agents.session_store import session_store
from app.services.knowledge_retrieval import LocalCrossEncoder, LocalSentenceTransformer
from tests.test_document_synthesis import trace
from tests.test_knowledge_retrieval import _WindowModel
from tests.test_rag_chat import db_session, settings


@pytest.mark.parametrize('kind', ['embedding', 'reranker'])
def test_concurrent_requests_share_one_cached_adapter(monkeypatch, tmp_path, kind):
    created = []
    start = Barrier(4)

    def constructor(*args, **kwargs):
        instance = object()
        created.append(instance)
        time.sleep(0.03)
        return instance

    monkeypatch.setattr(academic_tools,
        'LocalSentenceTransformer' if kind == 'embedding' else 'LocalCrossEncoder', constructor)

    def get_adapter(_):
        start.wait(timeout=2)
        if kind == 'embedding':
            return academic_tools._local_embedder(str(tmp_path), 'test', 128)
        return academic_tools._local_reranker(str(tmp_path))

    with ThreadPoolExecutor(max_workers=4) as pool:
        instances = list(pool.map(get_adapter, range(4)))
    assert len(created) == 1
    assert all(instance is instances[0] for instance in instances)


@pytest.mark.parametrize('kind', ['embedding', 'reranker', 'mixed'])
def test_shared_adapter_loads_once_and_serializes_inference(monkeypatch, tmp_path, kind):
    (tmp_path / 'config.json').write_text('{}')
    start, counter_lock = Barrier(4), Lock()
    loaded, active, maximum = [], 0, 0

    class Model(_WindowModel):
        def run(self, texts):
            nonlocal active, maximum
            with counter_lock:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.02)
            with counter_lock:
                active -= 1
            return texts

        def encode(self, texts, **kwargs):
            return super().encode(self.run(texts), **kwargs)

        def predict(self, pairs, **kwargs):
            return [0.5 for _ in self.run(pairs)]

    def load(*args, **kwargs):
        loaded.append(args)
        time.sleep(0.03)
        model = Model()
        if Path(args[0]).name == 'reranker':
            model.tokenizer = None
        return model

    monkeypatch.setitem(sys.modules, 'sentence_transformers', SimpleNamespace(
        SentenceTransformer=load, CrossEncoder=load))
    for directory in ['embedding', 'reranker']:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / 'config.json').write_text('{}')
    embedder = LocalSentenceTransformer(tmp_path / 'embedding')
    reranker = LocalCrossEncoder(tmp_path / 'reranker')

    def invoke(_):
        start.wait(timeout=2)
        return embedder.encode(['t1 t2']) if kind == 'embedding' or (kind == 'mixed' and _ % 2 == 0) else reranker.score('q', ['a'])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(invoke, range(4)))
    assert len(loaded) == (2 if kind == 'mixed' else 1)
    assert maximum == 1
    if kind == 'mixed':
        assert results[0] == results[2] and results[1] == results[3]
    else:
        assert all(result == results[0] for result in results)


def test_executor_cancellation_keeps_completed_siblings_and_blocks_finalization():
    async def scenario():
        finished = asyncio.Event()

        async def invoke(name, arguments, call_id):
            if name == 'slow':
                await finished.wait()
                await asyncio.Event().wait()
            finished.set()
            return {'status': 'OK', 'data': {'source': 'saved'}}, {'call_id': call_id}

        plan = ExecutionPlan(steps=[PlanStep(id='done', tool='fast'),
            PlanStep(id='pending', tool='slow'),
            PlanStep(id='child', tool='fast', depends_on=['pending'])])
        executor = PlannerExecutor(invoke, {'fast': object(), 'slow': object()})
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(executor.run(plan), timeout=0.05)
        assert list(executor.state.working_memory) == ['done']
        assert executor.state.working_memory['done'].output['data']['source'] == 'saved'
        report = verify_execution(executor.state)
        assert report.status == 'PARTIAL' and not report.can_finalize
        assert report.unusable_steps == ['pending', 'child']

    asyncio.run(scenario())


@pytest.mark.parametrize('completed', [0, 2])
def test_advisor_tool_timeout_preserves_plan_sources_and_identifies_missing_step(monkeypatch, tmp_path, completed):
    import langchain_google_genai
    model_calls = []
    session_id = 'timeout-' + uuid4().hex

    class Fake:
        def __init__(self, **kwargs): pass
        def with_structured_output(self, schema, method=None):
            class Invoker:
                async def ainvoke(self, messages):
                    model_calls.append(schema.__name__)
                    if schema.__name__ == 'DialogueRoute':
                        return {'intent': 'BUSINESS'}
                    assert schema.__name__ == 'ExecutionPlanProposal'
                    return {'intent': 'SOURCE_CONTENT', 'steps': [
                        {'id': f'step-{i}', 'tool': 'search_official_documents',
                         'arguments': {'query': f'hồ sơ hỗ trợ mục {i}'}, 'depends_on': []}
                        for i in range(3)]}
            return Invoker()

    class Executor(PlannerExecutor):
        async def _run_step(self, step, memory):
            if int(step.id[-1]) >= completed:
                await asyncio.Event().wait()
            return await super()._run_step(step, memory)

    cfg = settings(tmp_path / 'rag.sqlite3')
    cfg.gemini_tool_timeout_seconds = 0.05
    monkeypatch.setattr(advisor, 'get_settings', lambda: cfg)
    monkeypatch.setattr(advisor, 'PlannerExecutor', Executor)
    monkeypatch.setattr(langchain_google_genai, 'ChatGoogleGenerativeAI', Fake)

    def invoke(**kwargs):
        item = trace() | {'call_id': kwargs['call_id'], 'request_id': kwargs['request_id'],
                         'arguments': kwargs['arguments']}
        item['output']['reference_links'][0]['chunk_id'] = kwargs['call_id']
        session_store.add_trace(kwargs['session_id'], item)
        return item['output'], item

    monkeypatch.setattr(advisor, 'execute_tool', invoke)
    try:
        with db_session() as db:
            result = asyncio.run(advisor.answer('Cần hồ sơ hỗ trợ gì và xử lý ra sao?', None, db, session_id))
        assert result.status == 'UNKNOWN'
        assert len(result.execution_plan) == 3
        assert len(result.working_memory) == completed
        assert result.verification['status'] == ('PARTIAL' if completed else 'FAILED')
        assert model_calls == ['DialogueRoute', 'ExecutionPlanProposal']
        assert any(t['name'] == '__execution_timeout__' for t in result.tool_calls)
        assert not any(t['name'] == '__model_timeout__' for t in result.tool_calls)
        assert 'Gemini không phản hồi' not in result.summary
        assert any('hồ sơ hỗ trợ mục 2' in item for item in result.missing_inputs)
        if completed:
            assert any('https://dtdh.hnue.edu.vn/1014/123' in s.items for s in result.sections)
            assert len(result.result_blocks) == completed
    finally:
        session_store.delete(session_id)
