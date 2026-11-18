import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.services.knowledge_catalog import CatalogRequest, catalog_detail, list_catalog
from app.services.knowledge_store import KnowledgeStore


@pytest.fixture
def catalog_store(tmp_path):
    store = KnowledgeStore(tmp_path / 'catalog.sqlite3')
    with store.connection():
        pass
    return store


def add_source(store, title, *, url=None, kind='ATTACHMENT', article_ids=(), document_type=None,
               state='EXTRACTED', version_of=None, revoked=False, parent_count=1, forms=()):
    key = version_of or uuid4().hex
    url = url or f'https://example.org/{key}.pdf'
    with store.connection() as db:
        db.execute("INSERT OR IGNORE INTO knowledge_documents VALUES (?,?,?,?)", (key, kind, url, '2026-01-01'))
        version = db.execute('''INSERT INTO knowledge_document_versions
            (document_id,title,source_url,source_article_ids,content_checksum,conversion_status,imported_at)
            VALUES (?,?,?,?,?,?,?) RETURNING id''',
            (key, title, url, json.dumps(article_ids), uuid4().hex, state, '2026-01-01')).fetchone()[0]
        db.execute('''INSERT INTO knowledge_metadata_revisions
            (version_id,verification_status,document_type,note,actor,created_at,revoked_at)
            VALUES (?,?,?,?,?,?,?)''', (version, 'NEEDS_REVIEW', document_type, 'fixture', 'test', '2026-01-01',
                                       '2026-01-01' if revoked else None))
        for ordinal in range(parent_count):
            chunk = f'{version}:{ordinal}'
            db.execute('INSERT INTO knowledge_chunks VALUES (?,?,?,?,?,?,?,?,?)',
                (chunk, version, None, 'PARENT', ordinal, title, 1, 1, 'Fixture source text'))
            if ordinal < len(forms):
                db.execute('INSERT INTO knowledge_reviewed_chunks VALUES (?,?)',
                    (chunk, json.dumps({'table_preview': forms[ordinal]})))
    return key, version


def form(key='one', title='Đơn thử nghiệm', pages=2):
    return dict(table_id=key, title=title, preview_kind='FORM', images=[
        dict(url=f'/api/knowledge/assets/{str(page)*64}.png', pdf_page=page, role='TABLE_AND_CAPTION')
        for page in range(1, pages+1)])


def test_counts_forms_not_pages_chunks_or_repeated_context(catalog_store):
    add_source(catalog_store, 'Đơn riêng', document_type='FORM', parent_count=3,
               forms=[form(), form(), form()])
    add_source(catalog_store, 'Quy định có phụ lục', parent_count=2,
               forms=[form('a', 'Mẫu A'), form('b', 'Mẫu B')])
    data = list_catalog(catalog_store, CatalogRequest(group='ALL'))
    assert data.total_entries == data.total == 4
    assert {g.key:g.count for g in data.groups}['FORMS'] == 3
    assert len(data.items) == 4
    detail = catalog_detail(catalog_store, next(i.item_id for i in data.items if i.title=='Đơn thử nghiệm'))
    assert [image.pdf_page for image in detail.images] == [1, 2]


def test_latest_versions_revoked_missing_files_and_images_do_not_inflate(catalog_store):
    key, _ = add_source(catalog_store, 'Cũ', document_type='FORM')
    add_source(catalog_store, 'Mới', document_type='FORM', version_of=key)
    add_source(catalog_store, 'Thu hồi', revoked=True)
    add_source(catalog_store, 'Chưa tải', state='DOWNLOAD_FAILED', parent_count=0)
    add_source(catalog_store, 'Ảnh trong bài', kind='EMBEDDED_IMAGE')
    add_source(catalog_store, 'Không có chunk', parent_count=0)
    result = list_catalog(catalog_store, CatalogRequest(group='ALL'))
    assert [item.title for item in result.items] == ['Mới']


def test_latest_failed_version_does_not_resurrect_old_source(catalog_store):
    key, _ = add_source(catalog_store, 'Cũ')
    add_source(catalog_store, 'Mới chưa đọc', version_of=key, state='NEEDS_OCR', parent_count=0)
    assert list_catalog(catalog_store, CatalogRequest(group='ALL')).total == 0


def test_active_generation_excludes_old_form_chunks(catalog_store):
    _, version = add_source(catalog_store, 'Mẫu đổi chunk', document_type='FORM', parent_count=2,
                            forms=[form('old', 'Mẫu cũ'), form('new', 'Mẫu mới')])
    with catalog_store.connection() as db:
        db.execute('INSERT INTO knowledge_semantic_generations VALUES (?,?,?,?,?,?)',
            ('generation', version, 'fixture', '{}', 1, '2026-01-01'))
        db.execute('INSERT INTO knowledge_chunk_metadata VALUES (?,?,?,?,?,?,?,?,?)',
            (f'{version}:1', 'generation', 0, 1, '[]', 'FORM', '[]', '[]', 'Mẫu mới'))
    assert [i.title for i in list_catalog(catalog_store, CatalogRequest(group='FORMS')).items] == ['Mẫu mới']


def test_groups_inherit_publication_category_not_title_words(catalog_store):
    add_source(catalog_store, 'Bài Học phí', kind='ARTICLE', article_ids=['finance'],
               url='https://dtdh.hnue.edu.vn/1014/finance')
    add_source(catalog_store, 'Tên không chứa từ khóa', article_ids=['finance'])
    add_source(catalog_store, 'Bài quy chế', kind='ARTICLE', article_ids=['rules'],
               url='https://dtdh.hnue.edu.vn/1013/rules')
    add_source(catalog_store, 'Tệp 2', article_ids=['rules'])
    add_source(catalog_store, 'Bài văn bản', kind='ARTICLE', article_ids=['docs'],
               url='https://dtdh.hnue.edu.vn/1018/docs')
    add_source(catalog_store, 'Tệp 3', article_ids=['docs'])
    add_source(catalog_store, 'Học bổng trong tiêu đề nhưng chưa rõ nhóm')
    data = list_catalog(catalog_store, CatalogRequest())
    assert {g.key:g.count for g in data.groups} == {
        'FORMS':0,'DOCUMENTS':2,'FINANCE':2,'REGULATIONS':2,'OTHER':1}
    assert data.items == []


def test_paging_covers_every_item_and_names_are_not_rewritten(catalog_store):
    names = [f'Mẫu có tên dài {i:02d} (giữ nguyên phạm vi).docx' for i in range(23)]
    for name in names:
        add_source(catalog_store, name, document_type='FORM')
    pages = [list_catalog(catalog_store, CatalogRequest(group='FORMS',page=page)) for page in (1,2,3)]
    assert [len(page.items) for page in pages] == [10,10,3]
    assert {item.title for page in pages for item in page.items} == set(names)
    assert len({item.item_id for page in pages for item in page.items}) == 23
    assert list_catalog(catalog_store, CatalogRequest(group='FORMS',page=999)).page == 3


def test_title_filter_and_empty_results(catalog_store):
    add_source(catalog_store, 'Đơn xác nhận Sinh viên', document_type='FORM')
    add_source(catalog_store, 'Đơn xin nghỉ học', document_type='FORM')
    data = list_catalog(catalog_store, CatalogRequest(group='FORMS', query='xac nhan'))
    assert data.total == 1 and data.items[0].title == 'Đơn xác nhận Sinh viên'
    empty = list_catalog(catalog_store, CatalogRequest(group='FORMS',query="'; DROP TABLE knowledge_documents; --"))
    assert empty.total == 0 and empty.pages == 1 and empty.items == []
    assert catalog_detail(catalog_store, '0'*64) is None


@pytest.mark.parametrize('data',[{'page':0},{'page_size':1000},{'group':'GUESS'},{'owner_user_id':1}])
def test_request_rejects_unbounded_or_private_inputs(data):
    with pytest.raises(ValidationError):
        CatalogRequest(**data)


def test_form_pages_split_across_parent_contexts_are_merged(catalog_store):
    first=form(pages=2); second=dict(first,images=first['images'][1:]);first=dict(first,images=first['images'][:1])
    add_source(catalog_store,'Đơn nhiều trang',document_type='FORM',parent_count=2,forms=[first,second])
    page=list_catalog(catalog_store,CatalogRequest(group='FORMS'))
    assert page.total==1
    detail=catalog_detail(catalog_store,page.items[0].item_id)
    assert [image.pdf_page for image in detail.images]==[1,2]


def test_same_original_file_at_two_urls_is_counted_once_not_by_title(catalog_store):
    _,a=add_source(catalog_store,'Cùng file bản 1',url='https://example.org/a.pdf')
    _,b=add_source(catalog_store,'Cùng file bản 2',url='https://example.org/b.pdf')
    add_source(catalog_store,'Cùng file bản 2',url='https://example.org/c.pdf')
    with catalog_store.connection() as db:
        db.execute('UPDATE knowledge_document_versions SET source_checksum=? WHERE id IN (?,?)',('a'*64,a,b))
    data=list_catalog(catalog_store,CatalogRequest(group='ALL'))
    assert data.total==2
    assert {item.source_url for item in data.items}=={'https://example.org/b.pdf','https://example.org/c.pdf'}
