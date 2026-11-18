"""One row per chat turn a user sends: the per-user quota ledger and the Gemini token meter for admin billing."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


revision = "0015_chat_usage_events"
down_revision = "0014_conversation_title_custom"
branch_labels = None
depends_on = None


def upgrade():
    if "chat_usage_events" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "chat_usage_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("app_users.id"), nullable=False),
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column("turn_id", sa.String(length=100), nullable=False),
        sa.Column("request_id", sa.String(length=100), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="RUNNING"),
        sa.Column("llm_calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("input_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("models", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_chat_usage_events_user_created", "chat_usage_events", ["user_id", "created_at"])
    op.create_index("ix_chat_usage_events_created", "chat_usage_events", ["created_at"])


def downgrade():
    op.drop_index("ix_chat_usage_events_created", table_name="chat_usage_events")
    op.drop_index("ix_chat_usage_events_user_created", table_name="chat_usage_events")
    op.drop_table("chat_usage_events")
