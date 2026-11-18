"""Removal keeps blank source previews usable, including historical messages."""
import asyncio

import httpx
import pytest

from app.agents.advisor import _conversation_for_finalizer
from app.agents.presentation import _official_documents
from app.main import app
from app.schemas.api import AdvisorSourceTableBlock
from app.services.conversation_routing import compact_context
from app.services.document_synthesis import collect_sources
from tests.test_form_query_regressions import reviewed_form


def test_openapi_no_longer_exposes_form_recognition_autofill_or_export():
    assert not any(path.startswith('/api/advisor/forms') for path in app.openapi()['paths'])


@pytest.mark.parametrize('method,suffix', [('GET', ''), ('POST', '/autofill'), ('POST', '/render')])
def test_removed_endpoints_cannot_be_used(method, suffix):
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            response = await client.request(method, '/api/advisor/forms/' + 'a' * 64 + suffix,
                json={'values': {'full_name': 'Synthetic student'}} if method == 'POST' else None)
            assert response.status_code in (404, 405)
    asyncio.run(request())


def test_old_response_keeps_all_pages_and_source_without_reviving_editor():
    data = dict(block_id='old-form', type='source_table', title='Archived form', status='PARTIAL', evidence_tool_call_ids=['old-search'],
        table_id='form:old', source_url='https://example.edu/source.docx', form_template_id='a' * 64,
        images=[dict(url='/api/knowledge/assets/' + digit * 64 + '.png', pdf_page=page, role='TABLE_AND_CAPTION')
                for page, digit in [(1, 'a'), (2, 'b')]])
    saved = AdvisorSourceTableBlock.model_validate(data).model_dump()
    assert saved['images'] == data['images'] and saved['source_url'] == data['source_url']
    assert 'form_template_id' not in saved
    history = [{'role': 'assistant', 'content': {'presentation_blocks': [data], 'sections': []}}]
    for context in [compact_context(history), _conversation_for_finalizer(history)]:
        assert context[0]['content']['form_previews'] == [{'title': 'Archived form'}]


def test_new_form_preview_keeps_order_and_does_not_advertise_filling():
    trace = reviewed_form()
    reference = trace['output']['reference_links'][0]
    reviewed = reference['metadata']['reviewed_source']
    reviewed['source_sha256'] = 'c' * 64
    images = [dict(pdf_page=page, role='TABLE_AND_CAPTION', url='/api/knowledge/assets/' + digit * 64 + '.png')
              for page, digit in [(2, 'a'), (3, 'b')]]
    reviewed['table_preview'].update(table_id='form:new', title='Source form', images=images)
    blocks = _official_documents(trace)
    assert len(blocks) == 1
    assert blocks[0].model_dump()['images'] == images
    assert blocks[0].source_url == reference['source_url']
    assert 'form_template_id' not in blocks[0].model_dump()
    source = collect_sources([trace], 'Cho mẫu đăng ký phòng học')[0]
    assert source['has_images'] and source['preview_id'] == 'form:new'
    assert 'supports_filling' not in source
    assert not any(p['id'].startswith('A') for p in source['paragraphs'])
