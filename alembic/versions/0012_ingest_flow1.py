"""Flow 1: per-page readings, draft snapshots and the Codex quota stop. Existing jobs stay on the old path."""
from alembic import op
import sqlalchemy as sa


revision = "0012_ingest_flow1"
down_revision = "0011_ingest_source_structure"
branch_labels = None
depends_on = None


def _add(table, column):
    if column.name not in {item["name"] for item in sa.inspect(op.get_bind()).get_columns(table)}:
        op.add_column(table, column)


def upgrade():
    _add("knowledge_ingest_jobs", sa.Column("flow_version", sa.Integer(), nullable=False, server_default="1"))
    _add("knowledge_ingest_jobs", sa.Column("source_files", sa.JSON(), nullable=False, server_default="[]"))
    _add("knowledge_ingest_jobs", sa.Column("chunk_result", sa.JSON(), nullable=True))
    _add("knowledge_ingest_drafts", sa.Column("source_text", sa.Text(), nullable=True))
    _add("knowledge_ingest_drafts", sa.Column("assembly", sa.JSON(), nullable=True))
    _add("knowledge_ingest_settings", sa.Column("codex_paused_at", sa.DateTime(), nullable=True))
    _add("knowledge_ingest_settings", sa.Column("codex_paused_reason", sa.Text(), nullable=True))
    if "knowledge_ingest_pages" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "knowledge_ingest_pages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("knowledge_ingest_jobs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("page", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("pending", sa.String(16), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("page_type", sa.String(16), nullable=True),
        sa.Column("tables", sa.JSON(), nullable=True),
        sa.Column("continuation", sa.JSON(), nullable=True),
        sa.Column("furniture", sa.JSON(), nullable=False),
        sa.Column("issues", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("edited", sa.Boolean(), nullable=False),
        sa.Column("model", sa.String(80), nullable=True),
        sa.Column("effort", sa.String(16), nullable=True),
        sa.Column("prompt_version", sa.String(32), nullable=True),
        sa.Column("image_sha256", sa.String(64), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("job_id", "source", "page", name="uq_ingest_page"),
    )
    op.create_index("ix_knowledge_ingest_pages_job_id", "knowledge_ingest_pages", ["job_id"])


def downgrade():
    op.drop_index("ix_knowledge_ingest_pages_job_id", table_name="knowledge_ingest_pages")
    op.drop_table("knowledge_ingest_pages")
    op.drop_column("knowledge_ingest_settings", "codex_paused_reason")
    op.drop_column("knowledge_ingest_settings", "codex_paused_at")
    op.drop_column("knowledge_ingest_drafts", "assembly")
    op.drop_column("knowledge_ingest_drafts", "source_text")
    op.drop_column("knowledge_ingest_jobs", "chunk_result")
    op.drop_column("knowledge_ingest_jobs", "source_files")
    op.drop_column("knowledge_ingest_jobs", "flow_version")
