from copy import deepcopy

from app.services import document_synthesis as ds


def trace(text='Source condition.',native=None,**reviewed):
    data=dict(visual_review_status='PASS',preview_kind='FORM_WITH_INSTRUCTIONS',source_sha256='matching',
        native_word=dict(method='OOXML',source_sha256='matching',paragraphs=native or []),
        table_preview=dict(preview_kind='FORM_WITH_INSTRUCTIONS',table_id='fixture:1',title='Fixture form',images=[dict(pdf_page=1,url='/image.png')]))
    data.update(reviewed)
    return dict(name='search_official_documents',call_id='search',output=dict(status='NEEDS_REVIEW',
        reference_links=[dict(version_id=1,chunk_id='fixture',source_url='https://dtdh.hnue.edu.vn/1013/123',title='Fixture form',excerpt=text,metadata=dict(reviewed_source=data))]))


def collect(evidence):
    return ds.collect_sources([evidence],'Explain the conditions of this form')[0]


def test_word_copy_of_existing_source_is_not_sent_twice():
    s=collect(trace(native=[dict(id=12,text='Source condition.')]))
    assert s['paragraphs']==[dict(id='P1',text='Source condition.'),dict(id='M1',text='Các trang ảnh nguồn của mẫu này: 1.')]


def test_whitespace_duplicate_keeps_original_paragraph_id_and_words():
    s=collect(trace('Must register.\n\nMust take the exam.',native=[dict(id=5,text='Must   take the\nexam.')]))
    assert [p['id'] for p in s['paragraphs']]==['P1','P2','M1']
    assert s['paragraphs'][1]['text']=='Must take the exam.'


def test_different_native_condition_and_repeated_native_labels_survive():
    s=collect(trace(native=[dict(id=6,text='Not automatically exempt.'),dict(id=7,text='Signature'),dict(id=8,text='Signature')]))
    assert [(p['id'],p['text']) for p in s['paragraphs'] if p['id'].startswith('W')]==[
        ('W6','Not automatically exempt.'),('W7','Signature'),('W8','Signature')]


def test_similar_words_with_negation_numbers_or_case_are_not_deduplicated():
    parts=[dict(id=i,text=x) for i,x in enumerate(['Not exempt.','exempt.','Exempt at 2 credits.','Exempt!'])]
    s=collect(trace('Exempt.',native=parts))
    assert [p['text'] for p in s['paragraphs'] if p['id'].startswith('W')]==[p['text'] for p in parts]


def test_word_hash_mismatch_still_blocks_native_content():
    s=collect(trace(native_word=dict(method='OOXML',source_sha256='other',paragraphs=[dict(id=5,text='Forged')])) )
    assert not any(p['id'].startswith('W') for p in s['paragraphs'])


def test_metadata_role_and_original_evidence_are_preserved():
    e=trace('Source condition.',native=[dict(id=1,text='Source condition.')],purpose_labels=['Source condition.'])
    before=deepcopy(e);s=collect(e)
    assert e==before and s['text']=='Source condition.'
    assert any(p['id']=='M1' and p['text']=='Source condition.' for p in s['paragraphs'])
    assert s['has_images'] and s['preview_id']=='fixture:1'
    assert s['reference']['metadata']==e['output']['reference_links'][0]['metadata']


def test_other_sources_or_versions_never_share_dedup_state():
    e=trace(native=[dict(id=1,text='Source condition.')]);second=deepcopy(e['output']['reference_links'][0]);second.update(chunk_id='second',version_id=2)
    e['output']['reference_links'].append(second)
    sources=ds.collect_sources([e],'Explain')
    assert len(sources)==2
    assert all(s['paragraphs'][0]==dict(id='P1',text='Source condition.') for s in sources)


def test_retained_original_paragraph_can_still_support_rendered_answer():
    sources=ds.collect_sources([trace(native=[dict(id=1,text='Source condition.')])],'Explain')
    answer=ds.DocumentAnswer(points=[dict(question='Explain',content='Source condition.',source_id='S1',paragraph_ids=['P1'])])
    assert ds.render_answer(answer,sources)[0].content


def test_repeated_word_copies_do_not_evict_later_sources_from_context_budget():
    text='Source condition. '*250
    e=trace(text,native=[dict(id=3,text=text)])
    first=e['output']['reference_links'][0]
    for index in [2,3]:
        other=deepcopy(first);other.update(version_id=index,chunk_id='fixture-'+str(index))
        e['output']['reference_links'].append(other)
    sources=ds.collect_sources([e],'Explain')
    assert [(s['reference']['version_id'],s['chunk_id']) for s in sources]==[(1,'fixture'),(2,'fixture-2'),(3,'fixture-3')]
