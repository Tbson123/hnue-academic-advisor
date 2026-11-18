"""Synthetic memory/CAS checks; no live model or production database is used."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import sessionmaker

from app.core.database import Base
from app.models.entities import AppUser, ChatConversation, ChatMessage, UserTranscript
from app.services.conversation_memory import (
    ConversationSummaryDraft, estimate_token_upper_bound, message_record,
    prepare_incremental_summary, summary_context, validate_summary,
)
from app.services.conversations import ConversationRepository
from tests.test_postgres_storage import pg_target


@pytest.fixture
def repository(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'memory.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add_all([AppUser(id=i, username=f"synthetic-memory-{i}", password_hash="synthetic") for i in (1, 2)])
        db.add(UserTranscript(owner_user_id=1, version=4))
    yield ConversationRepository(factory), factory
    engine.dispose()


def append(repo, count=1, session_id="chat", owner=1, start=0, consent=True):
    repo.ensure(session_id, owner)
    if consent:
        repo.set_summary_consent(session_id, owner, True)
    for index in range(start, start + count):
        repo.append_exchange(session_id, owner, f"Tìm quy định về học phí lần {index}", {
            "request_id": f"request-{index}", "summary": "Đã tìm hai tài liệu",
            "sections": [], "citations": [{"source_url": "https://example.org/a"},
                                            {"source_url": "https://example.org/b"}],
            "tool_calls": [{"raw": "trace must not enter summary input"}],
        })


def reference(snapshot, sequence=1):
    message = next(message for message in snapshot["messages"] if message["sequence"] == sequence)
    return {"sequence": sequence, "content_hash": message["content_hash"]}


def draft(snapshot):
    return {"version": 1, "goals": [{"text": "Tra cứu quy định học phí", "references": [reference(snapshot)]}],
            "constraints": [], "open_questions": [],
            "selected_sources": [{"reference": reference(snapshot, 2), "source_index": 2}]}


def save(repo, snapshot, payload=None, covered=2, session_id="chat", owner=1):
    return repo.save_summary(session_id, owner, expected_history_revision=snapshot["history_revision"],
        expected_summary_version=snapshot["summary_version"], covered_sequence=covered,
        payload=payload if payload is not None else draft(snapshot))


def test_summary_survives_repository_restart_and_urls_resolve_only_selected_original(repository):
    repo, factory = repository
    append(repo)
    snapshot = repo.memory_snapshot("chat", 1)
    assert "tool_calls" not in snapshot["messages"][1]["content"]
    assert save(repo, snapshot)
    restored = ConversationRepository(factory).memory_snapshot("chat", 1)
    context = summary_context(restored)
    assert context["content"]["source_urls"] == ["https://example.org/b"]
    assert context["content"]["memory_kind"] == "conversation_summary"
    assert "Tra cứu quy định học phí" in context["content"]["summary"]
    assert restored["summary_version"] == snapshot["summary_version"] + 1 and restored["covered_sequence"] == 2
    with factory() as db:
        assert db.scalar(select(UserTranscript.version)) == 4
        assert db.scalar(select(ChatConversation.message_count)) == 2


def test_summary_is_scoped_to_owner_and_conversation(repository):
    repo, _ = repository
    append(repo)
    append(repo, session_id="other-chat", owner=2)
    snapshot = repo.memory_snapshot("chat", 1)
    assert save(repo, snapshot)
    with pytest.raises(PermissionError):
        repo.memory_snapshot("chat", 2)
    assert not save(repo, snapshot, owner=2)
    assert repo.memory_snapshot("other-chat", 2)["summary"] is None


def test_model_summary_requires_explicit_per_chat_consent(repository):
    repo, _ = repository
    metadata = repo.ensure("chat", 1)
    assert metadata["summary_model_consent"] is False
    append(repo, consent=False)
    snapshot = repo.memory_snapshot("chat", 1)
    assert snapshot["allow_model_summary"] is False
    assert not save(repo, snapshot)
    granted = repo.set_summary_consent("chat", 1, True)
    assert granted["summary_model_consent"] is True
    allowed = repo.memory_snapshot("chat", 1)
    assert allowed["history_revision"] > snapshot["history_revision"]
    assert allowed["allow_model_summary"] is True
    assert save(repo, allowed)
    repo.ensure("other-chat", 1)
    assert repo.memory_snapshot("other-chat", 1)["allow_model_summary"] is False


def test_consent_revoke_invalidates_summary_and_blocks_old_jobs_even_after_regrant(repository):
    repo, _ = repository
    append(repo, 2)
    granted = repo.memory_snapshot("chat", 1)
    assert save(repo, granted)
    before_revoke = repo.memory_snapshot("chat", 1)
    repo.set_summary_consent("chat", 1, False)
    revoked = repo.memory_snapshot("chat", 1)
    assert revoked["summary"] is None and revoked["covered_sequence"] == 0
    assert revoked["history_revision"] > before_revoke["history_revision"]
    assert revoked["summary_version"] > before_revoke["summary_version"]
    assert not save(repo, before_revoke, covered=4)
    repo.set_summary_consent("chat", 1, True)
    assert not save(repo, before_revoke, covered=4)
    assert save(repo, repo.memory_snapshot("chat", 1))


def test_consent_enforces_owner_boolean_and_idempotence(repository):
    repo, _ = repository
    append(repo)
    original = repo.memory_snapshot("chat", 1)
    with pytest.raises(PermissionError):
        repo.set_summary_consent("chat", 2, False)
    with pytest.raises(ValueError):
        repo.set_summary_consent("chat", 1, "true")
    repo.set_summary_consent("chat", 1, True)
    unchanged = repo.memory_snapshot("chat", 1)
    assert unchanged["history_revision"] == original["history_revision"]
    assert unchanged["summary_version"] == original["summary_version"]


@pytest.mark.parametrize("change", ["append", "cancel", "reset", "rewind", "delete"])
def test_writes_computed_before_a_history_change_are_rejected(repository, change):
    repo, _ = repository
    append(repo, 2)
    old = repo.memory_snapshot("chat", 1)
    assert save(repo, old)
    current = repo.memory_snapshot("chat", 1)
    if change == "append":
        append(repo, start=2)
    elif change == "cancel":
        repo.invalidate_memory("chat", 1)
    elif change == "reset":
        repo.reset_context("chat", 1, None)
    elif change == "rewind":
        repo.rewind("chat", 1, 3, "request-1")
    else:
        repo.delete("chat", 1)
    assert not save(repo, current, covered=4)
    if change != "delete":
        refreshed = repo.memory_snapshot("chat", 1)
        assert refreshed["history_revision"] > current["history_revision"]
        assert (refreshed["summary"] is not None) is (change == "append")


def test_same_revision_concurrent_summary_cannot_overwrite_winner(repository):
    repo, _ = repository
    append(repo, 2)
    snapshot = repo.memory_snapshot("chat", 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: save(repo, snapshot), range(2)))
    assert sorted(outcomes) == [False, True]
    assert repo.memory_snapshot("chat", 1)["summary_version"] == snapshot["summary_version"] + 1


@pytest.mark.parametrize("mutation", ["invented-url", "stale-hash", "future-reference", "missing-source", "extra-field"])
def test_summary_rejects_fabricated_provenance_or_generated_urls(repository, mutation):
    repo, _ = repository
    append(repo, 2)
    snapshot = repo.memory_snapshot("chat", 1)
    payload = draft(snapshot)
    if mutation == "invented-url":
        payload["goals"][0]["text"] = "Tài liệu https://invented.invalid/x"
    elif mutation == "stale-hash":
        payload["goals"][0]["references"][0]["content_hash"] = "a" * 64
    elif mutation == "future-reference":
        payload["goals"][0]["references"] = [reference(snapshot, 3)]
    elif mutation == "missing-source":
        payload["selected_sources"][0]["source_index"] = 3
    else:
        payload["source_urls"] = ["https://invented.invalid"]
    with pytest.raises(ValueError):
        save(repo, snapshot, payload)
    assert repo.memory_snapshot("chat", 1)["summary"] is None


@pytest.mark.parametrize("coverage", [0, 1, 3, 6, True])
def test_summary_coverage_is_complete_forward_only_exchange_prefix(repository, coverage):
    repo, _ = repository
    append(repo, 2)
    snapshot = repo.memory_snapshot("chat", 1)
    with pytest.raises(ValueError):
        save(repo, snapshot, covered=coverage)


@pytest.mark.asyncio
async def test_incremental_mock_summarizer_receives_previous_memory_and_only_new_older_prefix(repository):
    repo, _ = repository
    append(repo, 8)
    snapshot = repo.memory_snapshot("chat", 1)
    request = prepare_incremental_summary(snapshot, max_input_tokens=12000)
    assert request["covered_sequence"] == 10
    assert [item["sequence"] for item in request["messages"]] == list(range(1, 11))

    async def mock_summarizer(value):
        assert value["previous_summary"] is None
        return ConversationSummaryDraft.model_validate(draft(snapshot))

    payload = await mock_summarizer(request)
    assert save(repo, snapshot, payload, covered=request["covered_sequence"])
    append(repo, 2, start=8)
    updated = repo.memory_snapshot("chat", 1)
    next_request = prepare_incremental_summary(updated, max_input_tokens=12000)
    assert next_request["previous_summary"] == payload.model_dump()
    assert [item["sequence"] for item in next_request["messages"]] == [11, 12, 13, 14]
    assert max(item["sequence"] for item in next_request["messages"]) <= updated["message_count"] - 6
    assert updated["messages"][0]["content"] == snapshot["messages"][0]["content"]


def test_budget_uses_utf8_bytes_and_never_truncates_or_skips_a_message(repository):
    repo, _ = repository
    append(repo, 5)
    snapshot = repo.memory_snapshot("chat", 1)
    request = prepare_incremental_summary(snapshot, max_input_tokens=2000, max_output_tokens=1000)
    if request:
        assert estimate_token_upper_bound(request) + 1000 <= 2000
        assert request["messages"][0] == snapshot["messages"][0]
        assert request["covered_sequence"] % 2 == 0
    huge = deepcopy(snapshot)
    huge["messages"][0]["content"] = "đ" * 10000
    assert prepare_incremental_summary(huge) is None
    assert estimate_token_upper_bound("đ") == 2


def test_invalid_previous_summary_is_not_silently_reused(repository):
    repo, _ = repository
    append(repo, 5)
    snapshot = repo.memory_snapshot("chat", 1)
    snapshot.update(summary=draft(snapshot), covered_sequence=2)
    snapshot["summary"]["goals"][0]["references"][0]["content_hash"] = "0" * 64
    with pytest.raises(ValueError, match="stale"):
        prepare_incremental_summary(snapshot)
    with pytest.raises(ValueError, match="stale"):
        summary_context(snapshot)


def _upgrade(connection):
    path = Path(__file__).resolve().parents[1] / "alembic/versions/0013_conversation_memory.py"
    spec = spec_from_file_location("conversation_memory_migration", path)
    migration = module_from_spec(spec)
    spec.loader.exec_module(migration)
    with Operations.context(MigrationContext.configure(connection)):
        migration.upgrade()


def _check_migration(engine):
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        db.add(AppUser(id=41, username="synthetic-old", password_hash="synthetic"))
        db.add(UserTranscript(owner_user_id=41, version=7))
    with engine.begin() as connection:
        # Simulate the existing schema before 0013; no personal data is involved.
        for column in ("summary_model_consent", "summary_payload", "summary_covered_sequence", "summary_version", "history_revision"):
            connection.execute(text(f'ALTER TABLE chat_conversations DROP COLUMN {column}'))
        connection.execute(text("INSERT INTO chat_conversations "
            "(id,owner_user_id,title,message_count,created_at,updated_at) "
            "VALUES ('old',41,'Preserved',2,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"))
        connection.execute(ChatMessage.__table__.insert(), [
            {"conversation_id": "old", "sequence": 1, "role": "user", "content_text": "Old message", "payload": None},
            {"conversation_id": "old", "sequence": 2, "role": "assistant", "content_text": "Old answer", "payload": {"summary": "Old answer"}},
        ])
        _upgrade(connection)
        _upgrade(connection)
    repo = ConversationRepository(factory)
    old = repo.memory_snapshot("old", 41)
    assert old["summary"] is None and old["history_revision"] == 0 and old["summary_version"] == 0
    assert old["allow_model_summary"] is False
    assert repo.load("old", 41)["title"] == "Preserved"
    assert [message["content"] for message in repo.load("old", 41)["history"]] == ["Old message", {"summary": "Old answer"}]
    with factory() as db:
        assert db.scalar(select(UserTranscript.version)) == 7
    assert {column["name"] for column in inspect(engine).get_columns("chat_conversations")} >= {
        "history_revision", "summary_version", "summary_covered_sequence", "summary_payload", "summary_model_consent"}


def test_additive_migration_preserves_existing_chat_and_can_repeat(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'migration.db'}")
    try:
        _check_migration(engine)
    finally:
        engine.dispose()


def test_pg_memory_migration_and_cas(pg_target):
    url, schema = pg_target
    admin = create_engine(url, hide_parameters=True)
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    admin.dispose()
    engine = create_engine(url.set(query={"options": f"-csearch_path={schema}"}), hide_parameters=True)
    try:
        _check_migration(engine)
        factory = sessionmaker(engine, expire_on_commit=False)
        repo = ConversationRepository(factory)
        append(repo, owner=41)
        snapshot = repo.memory_snapshot("chat", 41)
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: save(repo, snapshot, owner=41), range(2)))
        assert sorted(outcomes) == [False, True]
    finally:
        engine.dispose()
