"""Add per-chat versioned memory without changing any existing messages or transcripts."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


revision = "0013_conversation_memory"
down_revision = "0012_ingest_flow1"
branch_labels = None
depends_on = None


def upgrade():
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("chat_conversations")}
    for column in (
        sa.Column("history_revision", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("summary_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("summary_covered_sequence", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("summary_payload", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=True),
        sa.Column("summary_model_consent", sa.Boolean(), nullable=False, server_default=sa.false()),
    ):
        if column.name not in existing:
            op.add_column("chat_conversations", column)


def downgrade():
    for name in ("summary_model_consent", "summary_payload", "summary_covered_sequence", "summary_version", "history_revision"):
        op.drop_column("chat_conversations", name)
