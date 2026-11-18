"""Regression using a synthetic archive, never production policy labels."""
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_source_scope import archive, URL_A


def candidates(store, version):
    return [r for r in HybridRetriever(store).lexical('needle học bổng', review=True, top_k=20)
            if r['version_id'] == version]


def test_content_question_keeps_distinct_sections_of_one_source(tmp_path):
    store, versions = archive(tmp_path, review=True, sections=3)
    rows = candidates(store, versions['A'])
    assert len({r['parent_chunk_id'] for r in rows}) == 3
    refs = HybridRetriever(store).discover_source_links(
        'Em phải đáp ứng những điều kiện nào để tiếp tục học?', candidates=rows, top_k=3)
    assert len(refs) == 3
    assert len({r['chunk_id'] for r in refs}) == 3
    assert all(r['source_url'] == URL_A for r in refs)


def test_repeated_children_do_not_duplicate_a_parent(tmp_path):
    store, versions = archive(tmp_path, review=True, sections=3)
    rows = candidates(store, versions['A'])
    refs = HybridRetriever(store).discover_source_links(
        'Em phải đáp ứng những điều kiện nào để tiếp tục học?',
        candidates=[rows[0], rows[0], rows[1]], top_k=3)
    assert len(refs) == 2


def test_content_section_budget_is_still_bounded(tmp_path):
    store, versions = archive(tmp_path, review=True, sections=3)
    refs = HybridRetriever(store).discover_source_links(
        'Em phải đáp ứng những điều kiện nào để tiếp tục học?',
        candidates=candidates(store, versions['A']), top_k=1)
    assert len(refs) == 1


def test_navigation_still_groups_one_link_per_article(tmp_path):
    store, versions = archive(tmp_path, review=True, sections=3)
    refs = HybridRetriever(store).discover_source_links(
        'Gửi em link học bổng', candidates=candidates(store, versions['A']), search_intent='LINK', top_k=3)
    assert len(refs) == 1
