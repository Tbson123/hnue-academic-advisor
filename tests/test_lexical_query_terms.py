import pytest
from pydantic import ValidationError

from app.agents.academic_tools import OfficialDocumentSearchInput
from app.services.knowledge_retrieval import HybridRetriever, _match_query
from tests.test_knowledge_retrieval import ready


@pytest.mark.parametrize('prefix', [' '.join(f'zz{i}' for i in range(30)), 'zz ' * 30])
def test_long_query_retrieves_subject_placed_after_conversational_prefix(tmp_path, prefix):
    retriever=HybridRetriever(ready(tmp_path))
    query=prefix+' học bổng'
    assert OfficialDocumentSearchInput(query=query).query==query
    assert retriever.lexical(query), 'The only indexed subject is at the end of a valid query'
    # Considering the whole query must never bypass source eligibility.
    assert retriever.lexical(query,document_types=['FORM'])==[]


def test_query_keeps_tail_numbers_and_deduplicates_terms_without_reordering():
    query=' '.join(f'zz{i}' for i in range(30))+' 950 K73 950'
    encoded=_match_query(query)
    assert encoded.endswith('"950" OR "K73"')
    assert encoded.count('"950"')==1


def test_tool_query_budget_and_literal_token_encoding_remain_bounded():
    with pytest.raises(ValidationError): OfficialDocumentSearchInput(query='x'*501)
    assert _match_query('học "bổng" OR 950')=='"học" OR "bổng" OR "OR" OR "950"'
    with pytest.raises(ValueError): _match_query('!!!')
