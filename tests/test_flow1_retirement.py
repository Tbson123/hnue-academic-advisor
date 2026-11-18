"""Flow1 is removed; crawling still delivers notices without touching legacy drafts."""
import re

import pytest
from sqlalchemy import event, func, select

from app.core.config import Settings
from app.main import app
from app.models.entities import (
    CrawlRun, KnowledgeIngestDraft, KnowledgeIngestJob, KnowledgeIngestMessage,
    KnowledgeIngestPage, KnowledgeIngestSettings, NoticeDelivery, PortalNotice,
)
from app.services.auth import create_user
from app.services.notifications import add_recipient, crawl_once
from tests.test_api import api_client
from tests.test_notifications import db, _category_notice, _FakePortal


@pytest.mark.asyncio
@pytest.mark.parametrize('admin', [False, True])
async def test_flow1_routes_removed_but_notification_routes_work(admin):
    async with api_client(admin=admin) as client:
        for method, path in [
            ('GET', ''), ('GET', '/settings'), ('PUT', '/settings'), ('POST', '/resume'),
            ('GET', '/1'), ('POST', '/1/messages'), ('POST', '/1/approve'),
            ('POST', '/1/reject'), ('POST', '/1/fallback'), ('POST', '/1/unpublish'),
            ('POST', '/1/rechunk'), ('POST', '/1/reread'), ('POST', '/1/recrop'),
            ('POST', '/1/page-text'), ('POST', '/1/passage'), ('POST', '/1/boundary'),
        ]:
            response = await client.request(method, '/api/admin/knowledge-jobs' + path, json={})
            assert response.status_code in {404, 405}, (method, path, response.status_code)
        assert (await client.get('/api/notifications')).status_code == 200
        assert (await client.get('/api/notification-recipients')).status_code == 200
        expected_admin = 200 if admin else 403
        assert (await client.get('/api/admin/crawl-runs')).status_code == expected_admin


def test_openapi_keeps_notice_catalog_and_source_assets_without_flow1():
    paths = app.openapi()['paths']
    assert not any(path.startswith('/api/admin/knowledge-jobs') for path in paths)
    assert '/api/notifications' in paths
    assert '/api/notification-recipients' in paths
    assert '/api/admin/crawl' in paths
    assert '/api/knowledge/catalog' in paths
    assert any(path.startswith('/api/knowledge/assets/') for path in paths)


@pytest.mark.parametrize('category', [1013, 1014])
def test_crawl_still_queues_email_but_never_creates_or_modifies_ingest_jobs(db, category):
    legacy = KnowledgeIngestJob(external_id='legacy', payload_hash='old', category_id=category,
        title='Bản nháp giữ nguyên', source_url='https://dtdh.hnue.edu.vn/1013/legacy',
        status='WAITING_ADMIN', model='retired-model', effort='medium', source_text='Chữ nguồn cũ')
    db.add(legacy)
    db.flush()
    draft = KnowledgeIngestDraft(job_id=legacy.id, revision=1, author='CODEX', groups=[],
                                source_text='Chữ nguồn cũ', note='Không được xuất bản hoặc xóa')
    db.add(draft)
    db.commit()
    user = create_user(db, 'flow1-retirement-test', 'synthetic-test-password', 'USER')
    add_recipient(db, user.id, 'stu999999999@hnue.edu.vn')
    models = (KnowledgeIngestJob, KnowledgeIngestDraft, KnowledgeIngestPage,
              KnowledgeIngestMessage, KnowledgeIngestSettings)
    before = {model.__tablename__: db.scalar(select(func.count()).select_from(model)) for model in models}

    def forbid_ingest_write(_conn, _cursor, statement, _parameters, _context, _many):
        if re.match(r'\s*(INSERT|UPDATE|DELETE)\b', statement, re.I):
            assert 'knowledge_ingest_' not in statement.lower(), statement

    settings = Settings(_env_file=None, database_url='sqlite:///:memory:',
        notice_send_on_initial_sync=False, knowledge_inference_url=None)
    event.listen(db.bind, 'before_cursor_execute', forbid_ingest_write)
    try:
        old = _category_notice('first', 'Thông báo đã có', category)
        new = _category_notice('second', 'Thông báo mới', category)
        first = crawl_once(db, settings, client_factory=lambda: _FakePortal([old]), deliver_email=False)
        second = crawl_once(db, settings, client_factory=lambda: _FakePortal([old, new]), deliver_email=False)
        repeat = crawl_once(db, settings, client_factory=lambda: _FakePortal([old, new]), deliver_email=False)
    finally:
        event.remove(db.bind, 'before_cursor_execute', forbid_ingest_write)
    assert first.initial_sync and first.queued_email_count == 0
    assert (second.status, second.inserted_count, second.queued_email_count) == ('SUCCESS', 1, 1)
    assert (repeat.inserted_count, repeat.queued_email_count) == (0, 0)
    assert db.scalar(select(func.count(PortalNotice.id))) == 2
    assert db.scalar(select(func.count(NoticeDelivery.id))) == 1
    assert db.scalar(select(func.count(CrawlRun.id))) == 3
    after = {model.__tablename__: db.scalar(select(func.count()).select_from(model)) for model in models}
    assert before == after
    db.refresh(legacy)
    db.refresh(draft)
    assert (legacy.status, legacy.source_text, legacy.published_manifest) == ('WAITING_ADMIN', 'Chữ nguồn cũ', None)
    assert draft.source_text == 'Chữ nguồn cũ'
