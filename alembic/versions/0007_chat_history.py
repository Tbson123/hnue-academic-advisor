"""Account-owned durable conversations and ordered message pairs."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_chat_history"
down_revision = "0006_user_transcripts"
branch_labels = None
depends_on = None


def upgrade():
    # The initial migration creates current metadata on a fresh installation.
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    if "chat_conversations" not in existing:
        op.create_table("chat_conversations",
            sa.Column("id", sa.String(100), primary_key=True),
            sa.Column("owner_user_id", sa.Integer, sa.ForeignKey("app_users.id"), nullable=False),
            sa.Column("title", sa.String(120), nullable=False),
            sa.Column("selected_student_id", sa.Integer),
            sa.Column("schedule_key", sa.String(100)),
            sa.Column("message_count", sa.Integer, nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("deleted_at", sa.DateTime(timezone=True)),
            sa.CheckConstraint("message_count >= 0", name="ck_chat_message_count"))
        op.create_index("ix_chat_conversations_owner_updated", "chat_conversations",
            ["owner_user_id", "deleted_at", "updated_at"])
    if "chat_messages" not in existing:
        op.create_table("chat_messages",
            sa.Column("id", sa.Integer, primary_key=True),
            sa.Column("conversation_id", sa.String(100), sa.ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False),
            sa.Column("sequence", sa.Integer, nullable=False),
            sa.Column("role", sa.String(20), nullable=False),
            sa.Column("content_text", sa.Text, nullable=False),
            sa.Column("payload", sa.JSON().with_variant(JSONB(), "postgresql")),
            sa.Column("request_id", sa.String(100)),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.UniqueConstraint("conversation_id", "sequence", name="uq_chat_message_sequence"),
            sa.UniqueConstraint("conversation_id", "request_id", name="uq_chat_message_request"),
            sa.CheckConstraint("role IN ('user', 'assistant')", name="ck_chat_message_role"))


def downgrade():
    op.drop_table("chat_messages")
    op.drop_table("chat_conversations")
