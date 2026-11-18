import pytest

from app.agents.academic_tools import OfficialDocumentSearchInput
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_postgres_storage import pg_target, pg_rag


@pytest.mark.parametrize('prefix',[' '.join(f'zz{i}' for i in range(30)),'zz '*30])
def test_pg_long_query_subject_is_not_dropped_and_scope_stays_enforced(pg_rag,prefix):
    store,_,_,_=pg_rag
    retriever=HybridRetriever(store)
    query=prefix+' needle'
    assert OfficialDocumentSearchInput(query=query).query==query
    assert [r['title'] for r in retriever.lexical(query,top_k=1)]==['global']
    assert {r['title'] for r in retriever.lexical(query,program='CNTT',cohort='K70')}=={'global','program','cohort'}
    assert retriever.lexical(query,document_types=['FORM'])==[]
