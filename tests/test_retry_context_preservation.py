from copy import deepcopy

import pytest

from app.services.document_synthesis import DocumentAnswer
from tests.test_document_rag_graph import answer,run,sources


@pytest.mark.asyncio
async def test_retry_keeps_source_of_an_already_supported_partial_answer():
    old=sources('known');before=deepcopy(old)
    draft=answer(old);draft.unanswered=['Another condition']
    async def compose(s):return draft if s==old else answer(s)
    async def retrieve():return [dict(sources('new-'+str(i))[0],id='S'+str(i+1))for i in range(8)]
    result=await run(old,compose,retrieve)
    assert 'known'in [s['chunk_id']for s in result['sources']]
    assert len(result['sources'])==8 and len({s['id']for s in result['sources']})==8
    assert old==before


@pytest.mark.parametrize('count,size',[(8,27),(4,6000)])
@pytest.mark.asyncio
async def test_preserved_sources_cannot_expand_budget_or_trigger_a_no_gain_composition(count,size):
    old=[dict(sources('known-'+str(i))[0],id='S'+str(i+1))for i in range(count)]
    for source in old:
        text=source['paragraphs'][0]['text'].ljust(size,' ')
        source['paragraphs'][0]['text']=source['text']=source['reference']['excerpt']=text
    draft=answer(old);draft.points[0].additional_sources=[dict(source_id=s['id'],paragraph_ids=['P1'])for s in old[1:]]
    draft=DocumentAnswer.model_validate(draft.model_dump());draft.unanswered=['Another condition']
    calls=0
    async def compose(s):
        nonlocal calls
        calls+=1;return draft if s==old else answer(s)
    async def retrieve():return sources('new')
    result=await run(old,compose,retrieve)
    assert result['decision']=='NO_NEW_CONTEXT' and calls==1
    assert result['sources']==old and result['draft']==draft
