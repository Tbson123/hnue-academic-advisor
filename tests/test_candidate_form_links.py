from copy import deepcopy

import pytest

from app.agents import advisor
from app.services.knowledge_answers import compact_reference_sections
from tests.test_candidate_form_review import candidate_form
from tests.test_document_repair import point, synthesis_app
from tests.test_document_synthesis import trace


def ranked_candidate(approval=None):
    evidence = trace()
    ref = evidence['output']['reference_links'][0]
    ref['metadata'].update(
        retrieval_selection={'strategy': 'ranked-form-candidate', 'search_intent': 'FORM'},
        reviewed_source={'table_preview': {'table_id': 'candidate', 'title': 'Mẫu thử nghiệm',
            'preview_kind': 'FORM', 'images': [{'url': '/api/knowledge/assets/' + 'a' * 64 + '.png',
                'pdf_page': 1, 'role': 'TABLE_AND_CAPTION'}]}})
    if approval is not None:
        ref['metadata']['retrieval_selection']['image_review_status'] = approval
    return evidence, ref


@pytest.mark.parametrize('approval', [None, 'REJECTED', 'NEEDS_REVIEW'])
def test_unapproved_candidate_has_no_direct_download_link(approval):
    _, ref = ranked_candidate(approval)
    before = deepcopy(ref)
    assert compact_reference_sections(ref, 'Cho mình mẫu phù hợp.') == []
    assert ref == before


def test_deterministic_fallback_cannot_promote_unreviewed_candidate_link():
    evidence, ref = ranked_candidate()
    response = advisor._deterministic_response('fixture', 'fixture', [evidence])
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)
    assert not any(ref['source_url'] in s.items for s in response.sections)


def test_semantically_approved_candidate_retains_its_direct_link():
    _, ref = ranked_candidate('SUPPORTED')
    sections = compact_reference_sections(ref, 'Cho mình mẫu phù hợp.')
    assert sections[0]['items'] == [ref['source_url']]


@pytest.mark.asyncio
async def test_reviewer_failure_does_not_leave_candidate_download_link(candidate_form):
    run, calls, _ = candidate_form
    response = await run({'image_source_ids': ['S1']}, review=RuntimeError('503 synthetic failure'))
    assert len(calls) == 2
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)
    assert not any('https://dtdh.hnue.edu.vn/1014/123' in s.items for s in response.sections)


@pytest.mark.asyncio
async def test_accepted_text_can_still_cite_its_source_without_image_approval(candidate_form):
    run, _, _ = candidate_form
    response = await run({'points': [point()]}, review={
        'checks': [{'point_index': 0, 'supported': True, 'reason': 'Khớp chữ nguồn.'}],
        'image_checks': []})
    assert any('15 ngày' in s.content for s in response.sections)
    assert any('https://dtdh.hnue.edu.vn/1014/123' in s.items for s in response.sections)
    assert not any(b.type == 'source_table' for b in response.presentation_blocks)
