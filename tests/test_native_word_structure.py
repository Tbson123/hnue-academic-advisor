import hashlib,zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from app.services.form_layout import with_native_word


def word_source(tmp_path,paragraphs):
    xml='<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+''.join('<w:p><w:r><w:t>'+escape(p)+'</w:t></w:r></w:p>'for p in paragraphs)+'</w:body></w:document>'
    path=tmp_path/'fixture.docx'
    with zipfile.ZipFile(path,'w')as z:z.writestr('word/document.xml',xml)
    sha=hashlib.sha256(path.read_bytes()).hexdigest();path.rename(tmp_path/(sha+'.docx'))
    return dict(reviewed_source=dict(visual_review_status='PASS',preview_kind='FORM_WITH_INSTRUCTIONS',source_sha256=sha)),sha


def test_native_word_preserves_numbered_steps_and_later_note_positions(tmp_path):
    metadata,_=word_source(tmp_path,['Quy trình:','Bước 1. Nộp hồ sơ.','Bước 2. Nhận kết quả.','','MẪU ĐƠN','','Lưu ý: Mang bản gốc.'])
    native=with_native_word(metadata,tmp_path)['reviewed_source']['native_word']
    assert native['structure']['procedures'][0]['step_ids']==[1,2]
    assert native['structure']['note_blocks'][0]['paragraph_ids']==[6]

from copy import deepcopy
import json
import pytest
from app.services.form_layout import _word_structure
from app.services.document_synthesis import collect_sources


def structure(texts, table_ids=()):
    return _word_structure([dict(id=i,text=t)for i,t in enumerate(texts)],set(table_ids))


def test_two_procedures_reset_numbering_without_merging_scopes():
    parsed=structure(['A:','Bước 1. A','Bước 2. B','','B:','Bước 1. C','Bước 2. D'])
    assert [p['step_ids']for p in parsed['procedures']]==[[1,2],[5,6]]
    assert [p['heading_id']for p in parsed['procedures']]==[0,4]
    assert 'scope'not in parsed


def test_missing_or_nonconsecutive_steps_are_diagnostic_not_auto_filled():
    parsed=structure(['Bước 2. A','Bước 4. B'])['procedures'][0]
    assert parsed['numbers']==[2,4]
    assert parsed['starts_at_one']is False and parsed['consecutive']is False
    assert parsed['step_ids']==[0,1]


def test_normal_prose_or_table_cell_is_not_a_numbered_procedure():
    assert structure(['Hỏi tại bước 1 nếu cần.','Bước A. Không phải số'])['procedures']==[]
    assert structure(['Bước 1. Chữ trong ô','Bước 2. Chữ trong ô'],[0,1])['procedures']==[]


def test_note_block_preserves_continuation_but_not_next_form_or_staff_field():
    parsed=structure(['Lưu ý: Nộp kèm bản gốc.','+ Giữ biên nhận.','Phần cán bộ:','Ghi chú................'])
    assert parsed['note_blocks']==[dict(paragraph_ids=[0,1])]
    parsed=structure(['Ghi chú:','Nếu năm đầu thì nộp sau khi xếp lịch.','Nếu năm sau thì nộp trước đăng ký.','','ĐƠN XIN ...'])
    assert parsed['note_blocks']==[dict(paragraph_ids=[0,1,2])]


def test_note_does_not_prove_it_applies_to_each_procedure():
    parsed=structure(['Bước 1. A','Bước 2. B','','Lưu ý: Chỉ một số trường hợp.'])
    assert parsed['note_blocks']==[dict(paragraph_ids=[3])]
    assert not any(k in p for p in parsed['procedures']for k in('notes','targets','scope','policy_verified'))


def source_from_native(native):
    return dict(name='search_official_documents',call_id='synthetic-source',output=dict(status='NEEDS_REVIEW',reference_links=[dict(
        version_id=1,chunk_id='synthetic-chunk',title='Tài liệu kiểm thử',source_url='https://drive.google.com/file/d/synthetic-test/view',
        excerpt='Tài liệu kiểm thử\n\nBước 1. Nộp hồ sơ.',metadata=dict(kind='ATTACHMENT',title='Tài liệu kiểm thử',source_url='https://drive.google.com/file/d/synthetic-test/view',conversion_status='EXTRACTED',verification_status='NEEDS_REVIEW',origin_article_urls=['https://dtdh.hnue.edu.vn/1013/999999'],reviewed_source=dict(
            visual_review_status='PASS',preview_kind='FORM_WITH_INSTRUCTIONS',source_sha256=native['source_sha256'],native_word=native)))]))


def test_native_to_context_ids_only_bind_provided_source_text_never_labels(tmp_path):
    metadata,_=word_source(tmp_path,['Quy trình:','Bước 1. Nộp hồ sơ.','Bước 2. Nhận kết quả.','','Lưu ý: Giữ bản gốc.'])
    native=with_native_word(metadata,tmp_path)['reviewed_source']['native_word']
    trace=source_from_native(native);before=deepcopy(trace)
    source=collect_sources([trace],'Hỏi thủ tục')[0]
    assert trace==before
    parsed=source['source_context']['native_structure'];texts={p['id']:p['text']for p in source['paragraphs']}
    for binding in parsed['paragraph_bindings']:
        original=next(p['text']for p in native['paragraphs']if p['id']==binding['native_id'])
        assert binding['paragraph_ids']
        for pid in binding['paragraph_ids']:
            assert pid.startswith(('P','W'))
            assert ' '.join(original.split())in ' '.join(texts[pid].split())


def test_wrong_native_checksum_never_adds_source_structure(tmp_path):
    metadata,_=word_source(tmp_path,['Bước 1. A','Bước 2. B'])
    native=with_native_word(metadata,tmp_path)['reviewed_source']['native_word']
    trace=source_from_native(native)
    trace['output']['reference_links'][0]['metadata']['reviewed_source']['source_sha256']='a'*64
    assert 'native_structure'not in collect_sources([trace],'Hỏi thủ tục')[0]['source_context']


def test_native_source_changed_bytes_are_not_used(tmp_path):
    metadata,sha=word_source(tmp_path,['Bước 1. A','Bước 2. B'])
    (tmp_path/(sha+'.docx')).write_bytes(b'changed')
    assert with_native_word(metadata,tmp_path)==metadata


from tests.test_document_repair import synthesis_app,point
from app.services.form_layout import NATIVE_STRUCTURE_PROMPT


@pytest.mark.asyncio
async def test_unstructured_source_keeps_existing_prompts(synthesis_app):
    run,calls,_=synthesis_app
    await run(dict(points=[point()]))
    assert len(calls)==2
    assert all(not m[0].content.endswith(NATIVE_STRUCTURE_PROMPT)for m in calls)


@pytest.mark.asyncio
async def test_native_structure_in_existing_source_payload_adds_no_model_call(synthesis_app,monkeypatch):
    from app.agents import advisor
    run,calls,_=synthesis_app
    # collect_sources is imported locally by advisor, so patch its defining module.
    from app.services import document_synthesis as ds
    collect=ds.collect_sources
    def enriched(*args,**kwargs):
        sources=collect(*args,**kwargs)
        for source in sources:source['source_context']['native_structure']={'procedures':[{'step_ids':[0]}]}
        return sources
    monkeypatch.setattr(ds,'collect_sources',enriched)
    await run(dict(points=[point()]))
    assert len(calls)==2
    for messages in calls:
        assert messages[0].content.endswith(NATIVE_STRUCTURE_PROMPT)
        assert json.loads(messages[1].content)['sources'][0]['source_structure']


def test_unlabeled_paragraph_between_consecutive_steps_is_preserved_not_dropped():
    parsed=structure(['Quy trình:','Bước 1. A','Bước 2. B','Một đoạn tiếp theo.','Bước 3. C'])
    assert len(parsed['procedures'])==1
    assert parsed['procedures'][0]['step_ids']==[1,2,4]
    assert parsed['procedures'][0]['intervening_ids']==[3]
    assert parsed['procedures'][0]['consecutive']is True


def test_unlabeled_paragraph_before_new_numbering_is_not_assigned_to_old_procedure():
    parsed=structure(['Bước 1. A','Bước 2. B','Tiêu đề khác:','Bước 1. C'])
    assert len(parsed['procedures'])==2
    assert parsed['procedures'][0]['intervening_ids']==[]
    assert parsed['procedures'][1]['heading_id']==2


def test_lettered_step_branches_are_preserved_without_merging_their_rules():
    parsed=structure(['Hướng dẫn:','Bước 1. A','Bước 2a. B','Đoạn phụ.','Bước 2b. C','Bước 3. D'])
    assert len(parsed['procedures'])==1
    group=parsed['procedures'][0]
    assert group['step_labels']==['1','2a','2b','3']
    assert group['intervening_ids']==[3]
    assert group['consecutive']is True
    assert 'scope'not in group


@pytest.mark.asyncio
async def test_source_metadata_limits_are_present_for_composer_and_reviewer(synthesis_app,monkeypatch):
    from app.services import document_synthesis as ds
    run,calls,_=synthesis_app;collect=ds.collect_sources
    def supplied(*args,**kwargs):
        sources=collect(*args,**kwargs)
        for source in sources:
            source['reference']['metadata'].update(published_at='2020-02-03',issued_on='2020-01-20')
            source['reference']['metadata']['reviewed_source']['warnings']=['Chưa đối chiếu được phạm vi của phụ lục với bài dẫn.']
        return sources
    monkeypatch.setattr(ds,'collect_sources',supplied)
    await run(dict(points=[point()]))
    assert len(calls)==2
    for messages in calls:
        meta=json.loads(messages[1].content)['sources'][0]['source_metadata']
        assert meta['published_at']=='2020-02-03' and meta['issued_on']=='2020-01-20'
        assert meta['warnings']==['Chưa đối chiếu được phạm vi của phụ lục với bài dẫn.']


@pytest.mark.parametrize('status',['FAIL','NEEDS_REVIEW',None])
def test_unreviewed_visual_source_never_promotes_cached_native_structure(tmp_path,status):
    metadata,_=word_source(tmp_path,['Bước 1. A','Bước 2. B'])
    native=with_native_word(metadata,tmp_path)['reviewed_source']['native_word']
    trace=source_from_native(native)
    trace['output']['reference_links'][0]['metadata']['reviewed_source']['visual_review_status']=status
    source=collect_sources([trace],'Thủ tục')[0]
    assert 'native_structure'not in source['source_context']
    assert all(not p['id'].startswith('W')for p in source['paragraphs'])


@pytest.mark.asyncio
async def test_source_metadata_preserves_dates_without_treating_them_as_answer_evidence(synthesis_app,monkeypatch):
    from app.services import document_synthesis as ds
    run,calls,_=synthesis_app;collect=ds.collect_sources
    def supplied(*args,**kwargs):
        sources=collect(*args,**kwargs)
        for source in sources:source['reference']['metadata']['published_at']='1998-11-19'
        return sources
    monkeypatch.setattr(ds,'collect_sources',supplied)
    response=await run(dict(points=[point(content='Hồ sơ nộp năm 1998.')]),dict(points=[]))
    assert not any('Theo nguồn đã lưu: Hồ sơ nộp năm 1998.'in s.content for s in response.sections)
    assert json.loads(calls[0][1].content)['sources'][0]['source_metadata']['published_at']=='1998-11-19'
