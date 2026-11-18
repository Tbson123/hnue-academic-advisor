"""Catalog uses the real PostgreSQL adapter on disposable synthetic schemas."""
from app.services.knowledge_catalog import CatalogRequest, list_catalog, catalog_detail
from app.services.postgres_knowledge import PostgresKnowledgeStore
from scripts.migrate_to_postgres import migrate_archive
from app.services.knowledge_retrieval import HybridRetriever
from tests.test_knowledge_retrieval import FakeEmbedder
from tests.test_postgres_storage import pg_target
from tests.test_knowledge_catalog import catalog_store, add_source, form


def test_pg_catalog_matches_sqlite_counts_pages_and_form_images(pg_target,catalog_store):
    url,schema=pg_target
    add_source(catalog_store,'Bài học phí',kind='ARTICLE',article_ids=['fees'],
               url='https://dtdh.hnue.edu.vn/1014/fees')
    add_source(catalog_store,'Quy định kèm mẫu',article_ids=['fees'],parent_count=2,
               forms=[form('a','Mẫu A',2),form('b','Mẫu B',3)])
    add_source(catalog_store,'Đơn riêng',document_type='FORM',forms=[form('own','Đơn riêng')])
    add_source(catalog_store,'Không còn dùng',revoked=True)
    HybridRetriever(catalog_store).index_vectors(FakeEmbedder())
    migrate_archive(catalog_store.path,url,kind='rag',schema=schema)
    configured=url.set(drivername='postgresql',query={'options':f'-csearch_path={schema},public'})
    store=PostgresKnowledgeStore(configured.render_as_string(hide_password=False))
    for request in [CatalogRequest(),CatalogRequest(group='FORMS',page_size=2),
                    CatalogRequest(group='FORMS',page_size=2,page=2),CatalogRequest(group='FINANCE')]:
        actual=list_catalog(store,request)
        expected=list_catalog(catalog_store,request)
        assert actual.model_dump()==expected.model_dump()
        for item in actual.items:
            assert catalog_detail(store,item.item_id)==catalog_detail(catalog_store,item.item_id)
    with store.read_connection() as db:
        assert db.execute('SHOW transaction_read_only').fetchone()[0]=='on'
