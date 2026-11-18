import pytest

from app.services.knowledge_chunking import semantic_chunks, source_links
from app.services.knowledge_metadata import metadata_for_chunk
from app.services.knowledge_retrieval import HybridRetriever, LocalCrossEncoder, VectorIndexUnavailable
from tests.test_source_discovery import source_store


def test_long_link_label_and_destination_are_never_split():
    url = 'https://hnue.edu.vn/register/' + 'long-path-' * 40 + '?next=(registration)'
    quote = f'[Đăng ký tại đây]({url})'
    text = '# Đăng ký\n\nKhông nộp khi thiếu hồ sơ.\n\n' + quote + '\n'
    groups = semantic_chunks(text, 'Đăng ký', child_chars=200, overlap=20, parent_chars=600)
    children = [c for g in groups for c in g['children']]
    assert any(quote in c['text'] and 'Không nộp' in c['text'] for c in children)
    for chunk in [c for g in groups for c in [g['parent'], *g['children']]]:
        assert text[chunk['start']:chunk['end']] == chunk['text']
        for link in chunk['links']:
            assert text[link['start']:link['end']] == link['quote']
            assert text[link['context_start']:link['context_end']] == link['context']
    assert any(link['url'] == url for c in children for link in c['links'])


def test_nested_headings_pages_tables_and_fenced_code_keep_context():
    header = '| Môn | Học phí |\n| --- | --- |\n'
    rows = ''.join(f'| Môn {i} | {i * 100000} đồng cho cả kỳ, không phải một tín chỉ |\n' for i in range(20))
    text = '# Học vụ\n\n## Trang 7\n\n### Điều 2. Học phí\n\n' + header + rows + '\n```text\n# Không phải tiêu đề\n````\n'
    groups = semantic_chunks(text, 'Học vụ', child_chars=200, overlap=40, parent_chars=500)
    children = [c for g in groups for c in g['children'] if c['page_start'] == 7]
    assert children and all(c['page_end'] == 7 for c in children)
    table = [c for c in children if '| Môn 19 |' in c['text']][0]
    assert table['heading_path'] == ['Học vụ', 'Trang 7', 'Điều 2. Học phí']
    assert header in table['retrieval_text']
    assert 'Không phải tiêu đề' not in table['heading_path']
    assert any('```text\n# Không phải tiêu đề\n````' in c['text'] for c in children)
    for row in rows.splitlines():
        assert any(row in c['text'] for c in children)


def test_sentences_and_negation_stay_intact_with_overlap():
    sentences = [f'Không được đăng ký môn {i} nếu chưa đạt môn tiên quyết trong chương trình.' for i in range(30)]
    text = '# Quy định\n\n' + ' '.join(sentences)
    chunks = [c for g in semantic_chunks(text, 'Quy định', child_chars=200, overlap=100, parent_chars=600) for c in g['children']]
    assert all(any(sentence in c['text'] for c in chunks) for sentence in sentences)
    assert all(len(c['text']) <= 200 for c in chunks)


def test_generations_preserve_old_citations_and_filter_old_vectors(tmp_path):
    store = source_store(tmp_path)
    with store.read_connection() as db:
        old = [dict(r) for r in db.execute('SELECT * FROM knowledge_chunks')]
        revision = db.execute('SELECT MAX(id) FROM knowledge_metadata_revisions').fetchone()[0]
    from tests.test_knowledge_retrieval import FakeEmbedder
    embedder = FakeEmbedder()
    retriever = HybridRetriever(store)
    retriever.index_vectors(embedder)
    first_count = store.build_semantic_chunks(1, child_chars=200, overlap=20, parent_chars=500)
    assert first_count > 0
    with pytest.raises(VectorIndexUnavailable):
        retriever.vector('học bổng', embedder, review=True)
    assert retriever.index_vectors(embedder) == first_count
    active_ids = {r['chunk_id'] for r in retriever.lexical('học bổng', review=True, top_k=100)}
    assert active_ids and active_ids.isdisjoint({r['id'] for r in old})
    assert {r['chunk_id'] for r in retriever.vector('học bổng', embedder, review=True, top_k=100)} >= active_ids
    with store.read_connection() as db:
        assert all(dict(db.execute('SELECT * FROM knowledge_chunks WHERE id=?', (r['id'],)).fetchone()) == r for r in old)
        assert db.execute('SELECT MAX(id) FROM knowledge_metadata_revisions').fetchone()[0] == revision
        metadata = metadata_for_chunk(db, 1, next(iter(active_ids)))
        assert metadata['chunking']['offset_basis'] == 'version_markdown'
        assert metadata['chunking']['active'] and metadata['scope'] == 'UNKNOWN'
        assert metadata['verification_status'] == 'NEEDS_REVIEW'
        count = db.execute('SELECT count(*) FROM knowledge_chunks').fetchone()[0]
    assert store.build_semantic_chunks(1, child_chars=200, overlap=20, parent_chars=500) == first_count
    with store.read_connection() as db:
        assert db.execute('SELECT count(*) FROM knowledge_chunks').fetchone()[0] == count
    store.build_semantic_chunks(1, child_chars=300, overlap=20, parent_chars=600)
    assert {r['chunk_id'] for r in retriever.lexical('học bổng', review=True, top_k=100)}.isdisjoint(active_ids)
    store.build_semantic_chunks(1, child_chars=200, overlap=20, parent_chars=500)
    assert {r['chunk_id'] for r in retriever.lexical('học bổng', review=True, top_k=100)} == active_ids


def test_old_read_only_archive_works_without_semantic_tables(tmp_path):
    store = source_store(tmp_path)
    with store.connection() as db:
        db.execute('DROP TABLE knowledge_chunk_metadata')
        db.execute('DROP TABLE knowledge_semantic_generations')
    rows = HybridRetriever(store).lexical('học bổng', review=True)
    assert rows and rows[0]['retrieval_text'] == rows[0]['excerpt']
    with store.read_connection() as db:
        assert metadata_for_chunk(db, 1, rows[0]['chunk_id'])['chunking'] is None


def test_raw_and_markdown_links_keep_balanced_parentheses_and_labels():
    text = '[Mẫu đăng ký](https://hnue.edu.vn/a_(b)?next=1 "Mẫu")\nhttps://hnue.edu.vn/b_(c).'
    links = source_links(text)
    assert [link['url'] for link in links] == ['https://hnue.edu.vn/a_(b)?next=1', 'https://hnue.edu.vn/b_(c)']
    assert links[0]['label'] == 'Mẫu đăng ký'
    assert not source_links('[bad](https://user:pass@hnue.edu.vn/a)')


def test_reranker_scores_complete_long_source_including_tail(tmp_path):
    class Tokenizer:
        model_max_length = 12

        def __call__(self, first, second=None, *, add_special_tokens, truncation,
                     verbose=False, return_offsets_mapping=False):
            assert truncation is False
            text = first if second is None else first + second
            result = {'input_ids': list(range(len(text) + (3 if add_special_tokens else 0)))}
            if return_offsets_mapping:
                result['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
            return result

    class Model:
        tokenizer = Tokenizer()
        max_length = 12

        def predict(self, pairs, **kwargs):
            self.pairs = pairs
            assert all(len(query) + len(text) + 3 <= 12 for query, text in pairs)
            return [9.0 if 'Z' in text else 0.1 for query, text in pairs]

    model = Model()
    reranker = LocalCrossEncoder(tmp_path)
    reranker._model = model
    text = 'x' * 40 + 'Z  '
    assert reranker.score('q', [text]) == [9.0]
    assert ''.join(document for query, document in model.pairs) == text
    with pytest.raises(ValueError, match='Câu hỏi'):
        reranker.score('q' * 20, ['document'])


def test_table_header_context_does_not_leak_between_tables():
    first = '| Tên môn | Tín chỉ |\n| --- | --- |\n'
    second = '| Năm học | Học phí |\n| --- | --- |\n'
    text = '# Dữ liệu\n\n' + first + '| A | 2 |\n\nQuy định học phí.\n\n' + second
    text += ''.join(f'| 20{i:02d} | {i} đồng |\n' for i in range(60))
    chunks = [c for g in semantic_chunks(text, 'Dữ liệu', child_chars=200, overlap=20, parent_chars=600) for c in g['children']]
    tail = next(c for c in chunks if '| 2059 |' in c['text'])
    assert second in tail['retrieval_text'] and first not in tail['retrieval_text']
