import json

import pytest

from app.agents.session_store import session_store
from tests.test_document_repair import audit, point, synthesis_app


@pytest.fixture
def candidate_form(synthesis_app, monkeypatch):
    add_trace = session_store.add_trace

    def candidate(session_id, trace):
        if trace['name'] == 'search_official_documents':
            trace['output']['reference_links'][0]['metadata']['retrieval_selection'] = {
                'strategy': 'ranked-form-candidate'}
        add_trace(session_id, trace)

    monkeypatch.setattr(session_store, 'add_trace', candidate)
    return synthesis_app


def image_check(supported=True, source_id='S1'):
    return {'source_id': source_id, 'supported': supported,
            'reason': 'Mục đích và đối tượng trong nguồn giả lập phù hợp.' if supported
                      else 'Mẫu giả lập dành cho thủ tục khác.'}


@pytest.mark.asyncio
@pytest.mark.parametrize('supported', [True, False])
async def test_candidate_image_requires_semantic_approval(candidate_form, supported):
    run, calls, _ = candidate_form
    response = await run({'image_source_ids': ['S1']},
        review={'checks': [], 'image_checks': [image_check(supported)]})
    assert len(calls) == 2
    payload = json.loads(calls[1][1].content)
    assert payload['image_review_source_ids'] == ['S1']
    images = [b for b in response.presentation_blocks if b.type == 'source_table']
    assert bool(images) is supported
    if not supported:
        assert response.status == 'UNKNOWN'
        assert audit(response)['image_source_ids'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('judgment', [
    {'checks': []},
    {'checks': [], 'image_checks': [image_check(source_id='S999')]},
    {'checks': [], 'image_checks': [image_check(), image_check()]},
    RuntimeError('503 public test error'),
])
async def test_unreviewed_candidate_never_leaks_through_error_fallback(candidate_form, judgment):
    run, calls, _ = candidate_form
    response = await run({'image_source_ids': ['S1']}, review=judgment)
    assert len(calls) == 2
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)
    output = next(t['output'] for t in response.tool_calls if t['name'] == '__document_synthesis__')
    assert output['status'] == 'REJECTED'


@pytest.mark.asyncio
@pytest.mark.parametrize('select_image', [True, False])
async def test_text_citation_does_not_approve_candidate_image(candidate_form, select_image):
    run, _, _ = candidate_form
    response = await run({'points': [point()], 'image_source_ids': ['S1'] if select_image else []},
        review={'checks': [{'point_index': 0, 'supported': True, 'reason': 'Khớp chữ nguồn giả lập.'}],
                'image_checks': [image_check(False)] if select_image else []})
    assert any('15 ngày' in s.content for s in response.sections)
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)


def test_fallback_hides_candidate_images_even_without_document_synthesis():
    from app.agents import advisor
    from tests.test_document_synthesis import trace
    evidence = trace()
    ref = evidence['output']['reference_links'][0]
    ref['metadata'].update(retrieval_selection={'strategy': 'ranked-form-candidate'},
        reviewed_source={'table_preview': {'table_id': 'candidate', 'title': 'Ảnh mẫu thử',
            'preview_kind': 'FORM', 'images': [{'url': '/api/knowledge/assets/'+'a'*64+'.png',
                'pdf_page': 1, 'role': 'TABLE_AND_CAPTION'}]}})
    response = advisor._deterministic_response('fixture', 'fixture', [evidence])
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize('inject_text', [False, True])
async def test_pure_blank_form_uses_image_only_schema_and_still_requires_review(candidate_form, inject_text):
    from app.services.document_synthesis import DOCUMENT_IMAGE_PROMPT
    run, calls, _ = candidate_form
    draft = {'image_source_ids': ['S1']}
    if inject_text:
        draft['points'] = [point()]
    response = await run(draft, message='Cho mình ảnh mẫu để tự điền.',
        route={'intent': 'BUSINESS', 'presentation': 'IMAGES',
               'search_requests': [{'query': 'Xin mẫu thử nghiệm', 'search_intent': 'FORM'}]},
        review={'checks': [], 'image_checks': [image_check()]})
    assert calls[0][0].content == DOCUMENT_IMAGE_PROMPT
    assert len(calls) == (1 if inject_text else 2)
    assert any(b.type == 'source_table' for b in response.presentation_blocks) is not inject_text
