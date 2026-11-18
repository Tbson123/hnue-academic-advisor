"""Upgrade both fresh databases and pre-history installations without changing existing rows."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import AppUser, ChatConversation, ChatMessage
from tests.test_postgres_storage import pg_target


def upgrade(connection):
    path = Path(__file__).resolve().parents[1] / 'alembic/versions/0007_chat_history.py'
    spec = spec_from_file_location('chat_history_migration', path)
    migration = module_from_spec(spec)
    spec.loader.exec_module(migration)
    with Operations.context(MigrationContext.configure(connection)):
        migration.upgrade()


def check_upgrade(engine, *, fresh):
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(AppUser(id=42, username='synthetic-existing-owner', password_hash='synthetic'))
        db.commit()
    if not fresh:
        ChatMessage.__table__.drop(engine)
        ChatConversation.__table__.drop(engine)
    with engine.begin() as connection:
        upgrade(connection)
        upgrade(connection)  # safe after metadata-created tables / repeated startup
    with Session(engine) as db:
        assert db.scalar(select(AppUser.username).where(AppUser.id == 42)) == 'synthetic-existing-owner'
    inspector = inspect(engine)
    assert {'chat_conversations', 'chat_messages'} <= set(inspector.get_table_names())
    assert inspector.get_indexes('chat_conversations')[0]['name'] == 'ix_chat_conversations_owner_updated'
    assert {c['name'] for c in inspector.get_unique_constraints('chat_messages')} == {
        'uq_chat_message_sequence', 'uq_chat_message_request'}


@pytest.mark.parametrize('fresh', [True, False])
def test_sqlite_fresh_and_existing_upgrade(tmp_path, fresh):
    engine = create_engine(f'sqlite:///{tmp_path / "migration.db"}')
    try:
        check_upgrade(engine, fresh=fresh)
    finally:
        engine.dispose()


@pytest.mark.parametrize('fresh', [True, False])
def test_pg_fresh_and_existing_upgrade(pg_target, fresh):
    url, schema = pg_target
    admin = create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    admin.dispose()
    engine = create_engine(url.set(query={'options': f'-csearch_path={schema}'}), hide_parameters=True)
    try:
        with engine.connect() as connection:
            assert connection.scalar(text('SELECT current_schema()')) == schema
            assert connection.scalar(text("SELECT to_regclass('app_users')")) is None
        check_upgrade(engine, fresh=fresh)
        assert str(next(c['type'] for c in inspect(engine).get_columns('chat_messages') if c['name'] == 'payload')) == 'JSONB'
    finally:
        engine.dispose()


def test_pg_startup_reference_seed_can_run_twice(pg_target):
    from app.data.seed import ensure_reference_curriculum
    from app.models.entities import RequirementGroup
    url, schema = pg_target
    admin = create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    admin.dispose()
    engine = create_engine(url.set(query={'options': f'-csearch_path={schema}'}), hide_parameters=True)
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            first = ensure_reference_curriculum(db)
            expected = [(g.name, g.course_codes) for g in db.scalars(select(RequirementGroup).order_by(RequirementGroup.name))]
            second = ensure_reference_curriculum(db)
            assert second.id == first.id
            assert [(g.name, g.course_codes) for g in db.scalars(select(RequirementGroup).order_by(RequirementGroup.name))] == expected
    finally:
        engine.dispose()


def test_every_alembic_revision_id_fits_the_version_column():
    """alembic_version.version_num is varchar(32); a longer id fails only at deploy time (seen 14/11/2026)."""
    import re
    from pathlib import Path
    too_long = [(path.name, rev) for path in Path("alembic/versions").glob("*.py")
                for rev in re.findall(r'^revision = "([^"]+)"', path.read_text(encoding="utf-8"), re.M) if len(rev) > 32]
    assert too_long == []
