"""Stored transcript data remains intact after retiring all product entrypoints."""
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import AppUser, UserTranscript, UserTranscriptRevision, UserTranscriptRow
from app.agents.session_store import session_store
from app.agents.tools import catalog, execute_tool

ROWS = [
    {"course_code": "COMP301", "course_name": "Môn đạt", "credits": 3.0, "grade_point": 1.0},
    {"course_code": "COMP302", "course_name": "Chưa có điểm", "credits": 3.0, "grade_point": None},
    {"course_code": "COMP303", "course_name": "Chưa đạt", "credits": 2.0, "grade_point": 0.0},
]


def stored(db, owner):
    """Everything kept for an account, read straight from the preserved tables."""
    db.expire_all()
    transcript = db.query(UserTranscript).filter_by(owner_user_id=owner).one_or_none()
    if transcript is None:
        return None
    rows = db.query(UserTranscriptRow).filter_by(transcript_id=transcript.id).order_by(UserTranscriptRow.position).all()
    history = db.query(UserTranscriptRevision).filter_by(transcript_id=transcript.id).all()
    return transcript.version, [row.payload for row in rows], [(item.version, item.rows) for item in history]


@pytest.fixture
def context(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'transcript.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        users = [AppUser(username=f"synthetic-owner-{i}", password_hash="synthetic") for i in range(2)]
        db.add_all(users)
        db.commit()
        owners = [user.id for user in users]
        sid = uuid4().hex
        session_store.create(sid, owner_user_id=owners[0])
        transcript = UserTranscript(owner_user_id=owners[0], version=1)
        db.add(transcript)
        db.flush()
        db.add_all(UserTranscriptRow(id=uuid4().hex, transcript_id=transcript.id, position=index, payload=row)
                   for index, row in enumerate(ROWS))
        db.add(UserTranscriptRevision(transcript_id=transcript.id, version=1, operation="SAVE_PASTE", rows=ROWS))
        db.commit()
        yield db, sid, owners
        session_store.delete(sid)
    engine.dispose()


def test_saved_rows_survive_without_auto_hydration(context):
    db, sid, owners = context
    saved = stored(db, owners[0])
    with Session(db.get_bind()) as other:
        assert stored(other, owners[0]) == saved
    new_id = uuid4().hex
    state = session_store.create(new_id, owner_user_id=owners[0])
    assert 'transcript' not in state and 'selected_student_id' not in state
    assert state['history'] == []
    assert [row['grade_point'] for row in saved[1]] == [1, None, 0]
    assert stored(db, owners[1]) is None
    session_store.delete(new_id)


@pytest.mark.parametrize('name', [
    'add_transcript_row', 'update_transcript_row', 'delete_transcript_row',
    'restore_transcript_revision', 'replace_session_transcript', 'get_student_transcript',
    'get_academic_status', 'lookup_academic_rules', 'check_graduation_progress',
])
@pytest.mark.parametrize('confirmed', [False, True])
def test_retired_dispatch_cannot_read_restore_or_modify_saved_rows(context, name, confirmed):
    db, sid, owners = context
    before = stored(db, owners[0])
    assert name not in {item['name'] for item in catalog()}
    result, _ = execute_tool(name=name, arguments={'revision': 1}, session_id=sid, db=db,
                             request_id=uuid4().hex, confirmed=confirmed)
    assert result['status'] == 'UNSUPPORTED' and not result.get('confirmation_token')
    assert stored(db, owners[0]) == before


@pytest.mark.parametrize("existing_database", [False, True])
def test_migration_fresh_and_existing_database(tmp_path, existing_database):
    import os
    import subprocess
    import sys
    from sqlalchemy import inspect
    url = f"sqlite:///{tmp_path / 'migration.db'}"
    engine = create_engine(url)
    env = {**os.environ, "DATABASE_URL": url}

    def alembic(*args):
        result = subprocess.run([sys.executable, "-m", "alembic", *args], env=env, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr

    if existing_database:
        Base.metadata.create_all(engine, tables=[table for table in Base.metadata.sorted_tables if not table.name.startswith("user_transcript")])
        alembic("stamp", "0005_google_identity")
    alembic("upgrade", "head")
    assert {"user_transcripts", "user_transcript_rows", "user_transcript_revisions"} <= set(inspect(engine).get_table_names())
    alembic("upgrade", "head")
    engine.dispose()
