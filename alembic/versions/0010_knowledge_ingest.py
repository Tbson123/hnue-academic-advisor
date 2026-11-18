"""Queue, drafts and Admin chat for documents awaiting approval into the knowledge store."""
from alembic import op
import sqlalchemy as sa


revision = "0010_knowledge_ingest"
down_revision = "0009_notice_highlights"
branch_labels = None
depends_on = None


def upgrade():
    tables = set(sa.inspect(op.get_bind()).get_table_names())
    if "knowledge_ingest_jobs" not in tables:
        op.create_table(
            "knowledge_ingest_jobs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("notice_id", sa.Integer(), index=True),
            sa.Column("external_id", sa.String(80), nullable=False, index=True),
            sa.Column("payload_hash", sa.String(64), nullable=False),
            sa.Column("category_id", sa.Integer(), nullable=False),
            sa.Column("title", sa.String(500), nullable=False),
            sa.Column("source_url", sa.Text(), nullable=False),
            sa.Column("published_at", sa.DateTime()),
            sa.Column("status", sa.String(32), nullable=False, index=True),
            sa.Column("model", sa.String(80), nullable=False),
            sa.Column("effort", sa.String(16), nullable=False),
            sa.Column("codex_session_id", sa.String(80)),
            sa.Column("source_text", sa.Text(), nullable=False),
            sa.Column("warnings", sa.JSON(), nullable=False),
            sa.Column("revision", sa.Integer(), nullable=False),
            sa.Column("approved_revision", sa.Integer()),
            sa.Column("approved_by", sa.String(160)),
            sa.Column("approved_at", sa.DateTime()),
            sa.Column("published_manifest", sa.JSON()),
            sa.Column("last_error", sa.Text()),
            sa.Column("next_attempt_at", sa.DateTime()),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.Column("updated_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("external_id", "payload_hash", name="uq_ingest_job_source_version"),
        )
    if "knowledge_ingest_drafts" not in tables:
        op.create_table(
            "knowledge_ingest_drafts",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("job_id", sa.Integer(), sa.ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), nullable=False, index=True),
            sa.Column("revision", sa.Integer(), nullable=False),
            sa.Column("author", sa.String(16), nullable=False),
            sa.Column("groups", sa.JSON(), nullable=False),
            sa.Column("note", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
            sa.UniqueConstraint("job_id", "revision", name="uq_ingest_draft_revision"),
        )
    if "knowledge_ingest_messages" not in tables:
        op.create_table(
            "knowledge_ingest_messages",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("job_id", sa.Integer(), sa.ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), nullable=False, index=True),
            sa.Column("role", sa.String(16), nullable=False),
            sa.Column("author", sa.String(160)),
            sa.Column("content", sa.Text(), nullable=False),
            sa.Column("handled", sa.Boolean(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
    if "knowledge_ingest_settings" not in tables:
        op.create_table(
            "knowledge_ingest_settings",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("model", sa.String(80), nullable=False),
            sa.Column("effort", sa.String(16), nullable=False),
            sa.Column("available", sa.JSON(), nullable=False),
            sa.Column("runner_seen_at", sa.DateTime()),
        )


def downgrade():
    for table in ("knowledge_ingest_messages", "knowledge_ingest_drafts", "knowledge_ingest_settings", "knowledge_ingest_jobs"):
        op.drop_table(table)
