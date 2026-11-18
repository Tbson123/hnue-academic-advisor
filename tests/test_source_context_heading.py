from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from app.services.document_synthesis import collect_sources, DocumentAnswer, render_answer
from app.services import knowledge_hierarchy
from tests.test_document_synthesis import trace


@pytest.fixture
def source_context(tmp_path, monkeypatch):
    article = dict(TieuDe='Quy trình hỗ trợ', NoiDung='<p>1. Áp dụng cho sinh viên có giấy xác nhận:</p><p>a) Nộp tại Văn phòng khoa.</p><p>b) Kèm bản sao giấy tờ.</p><p>2. Mục tiếp theo.</p>')
    archive = json.dumps(article, ensure_ascii=False).encode()
    sha = hashlib.sha256(archive).hexdigest()
    section = article['TieuDe'] + ' > Khoản 1 > Điểm b'
    content = section + '\n\n1. Áp dụng cho sinh viên có giấy xác nhận:\n\na) Nộp tại Văn phòng khoa.\n\nb) Kèm bản sao giấy tờ.'
    evidence = trace(content)
    ref = evidence['output']['reference_links'][0]
    ref.update(title=article['TieuDe'], section=section)
    ref['metadata'].update(kind='ARTICLE', source_checksum=sha, original_artifact_path='artifacts/'+sha+'.json', reviewed_source=dict(
        source_sha256=sha, heading_path=section.split(' > '), source_unit_id='unit',
        context_line_refs=['unit:html-0','unit:html-2'], own_line_refs=['unit:html-4']))
    path = tmp_path/'artifacts'/(sha+'.json')
    path.parent.mkdir(); path.write_bytes(archive)
    monkeypatch.setattr('app.core.config.get_settings', lambda:SimpleNamespace(knowledge_rag_path=tmp_path/'rag.sqlite3'))
    paragraphs = [dict(id=f'P{i+1}',text=p) for i,p in enumerate(content.split('\n\n'))]
    return evidence, ref, paragraphs, archive, path


def test_source_heading_qualifies_model_answer_even_if_model_omits_it(source_context):
    evidence, _, _, _, _ = source_context
    before = deepcopy(evidence)
    sources = collect_sources([evidence], 'Giấy tờ cần gì?')
    draft = DocumentAnswer(points=[dict(question='Giấy tờ', content='Kèm bản sao giấy tờ.',source_id='S1',paragraph_ids=['P4'])])
    rendered = render_answer(draft, sources)
    assert rendered[0].content == ('Mục trong tài liệu: 1. Áp dụng cho sinh viên có giấy xác nhận:\n\n'
        'Theo nguồn đã lưu: Kèm bản sao giấy tờ.')
    assert evidence == before and draft.points[0].content == 'Kèm bản sao giấy tờ.'
    assert sources[0]['text'] == evidence['output']['reference_links'][0]['excerpt']
    assert rendered[0].evidence_tool_call_ids == ['docs']


def test_literal_roles_preserve_context_and_target(source_context):
    _, ref, paragraphs, archive, _ = source_context
    result = knowledge_hierarchy.source_paragraph_roles(ref, paragraphs, archive)
    assert result['context_paragraph_ids'] == ['P2','P3']
    assert result['content_paragraph_ids'] == ['P4']
    assert result['parent_heading'] == paragraphs[1]['text']


def test_repeated_point_does_not_duplicate_heading_or_answer(source_context):
    evidence, _, _, _, _ = source_context
    sources = collect_sources([evidence], 'Giấy tờ cần gì?')
    point = dict(question='Giấy tờ', content='Kèm bản sao giấy tờ.', source_id='S1', paragraph_ids=['P4'])
    rendered = render_answer(DocumentAnswer(points=[point, point]), sources)
    assert rendered[0].content.count('Mục trong tài liệu:') == 1
    assert rendered[0].content.count('Kèm bản sao giấy tờ.') == 1


def test_trusted_heading_cannot_supply_a_fabricated_number(source_context):
    evidence, _, _, _, _ = source_context
    sources = collect_sources([evidence], 'Giấy tờ cần gì?')
    point = dict(question='Giấy tờ', content='Cần 1 bản sao.', source_id='S1', paragraph_ids=['P4'])
    with pytest.raises(ValueError, match='UNSUPPORTED_NUMBER'):
        render_answer(DocumentAnswer(points=[point]), sources)


def test_verified_context_can_include_a_later_sibling(source_context):
    _, ref, paragraphs, archive, _ = source_context
    ref['section'] = ref['section'].replace('Điểm b','Điểm a')
    source = ref['metadata']['reviewed_source']
    source.update(heading_path=ref['section'].split(' > '), context_line_refs=['unit:html-0','unit:html-4'], own_line_refs=['unit:html-2'])
    paragraphs[0]['text'] = ref['section']
    paragraphs[2]['text'], paragraphs[3]['text'] = paragraphs[3]['text'], paragraphs[2]['text']
    result = knowledge_hierarchy.source_paragraph_roles(ref, paragraphs, archive)
    assert result['context_paragraph_ids'] == ['P2','P3'] and result['content_paragraph_ids'] == ['P4']


def test_mixed_paragraph_retains_literal_parent_without_reclassifying_body(source_context):
    _, ref, paragraphs, archive, _ = source_context
    mixed = [paragraphs[0], dict(id='P2',text='\n'.join(p['text'] for p in paragraphs[1:]))]
    result = knowledge_hierarchy.source_paragraph_roles(ref,mixed,archive)
    assert result['context_paragraph_ids'] == [] and result['content_paragraph_ids'] == []
    assert result['mixed_paragraph_ids'] == ['P2']
    assert result['parent_heading'] == paragraphs[1]['text']


@pytest.mark.parametrize('failure', ['bytes','text','parent','cross_section','table','footnote','path'])
def test_unproven_structure_does_not_invent_a_heading(source_context, failure):
    evidence, ref, paragraphs, archive, path = source_context
    if failure == 'bytes': path.write_bytes(archive+b' ')
    elif failure == 'text':
        ref['excerpt'] = ref['excerpt'].replace('có giấy xác nhận','không cần giấy xác nhận')
    elif failure == 'parent':
        ref['section'] = ref['section'].replace('Khoản 1','Khoản 2')
        ref['excerpt'] = ref['excerpt'].replace('Khoản 1','Khoản 2')
        ref['metadata']['reviewed_source']['heading_path'][1] = 'Khoản 2'
    elif failure == 'cross_section':ref['metadata']['reviewed_source']['context_line_refs'].append('unit:html-6')
    elif failure == 'table':ref['metadata']['reviewed_source']['table_preview']={'table_id':'t'}
    elif failure == 'footnote':ref['metadata']['reviewed_source']['footnotes']=[{'text':'Điều kiện bổ sung'}]
    elif failure == 'path':ref['metadata']['original_artifact_path']='../artifacts/'+path.name
    sources=collect_sources([evidence], 'Giấy tờ cần gì?')
    assert sources and not sources[0]['source_context']
    assert not knowledge_hierarchy.source_paragraph_roles(ref, paragraphs, archive+b' ')
