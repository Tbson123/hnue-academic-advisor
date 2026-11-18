"""A person's own rating of an answer, sent on purpose from the chat."""
from alembic import op
import sqlalchemy as sa


revision = "0017_answer_feedback"
down_revision = "0016_profile_consent"
branch_labels = None
depends_on = None


def upgrade():
    if "answer_feedback" in sa.inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "answer_feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("app_users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("conversation_id", sa.String(length=100),
                  sa.ForeignKey("chat_conversations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", sa.String(length=100), nullable=False),
        sa.Column("rating", sa.String(length=8), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("conversation_id", "request_id", name="uq_answer_feedback_request"),
        sa.CheckConstraint("rating IN ('UP', 'DOWN')", name="ck_answer_feedback_rating"),
    )
    op.create_index("ix_answer_feedback_created", "answer_feedback", ["created_at"])


def downgrade():
    op.drop_index("ix_answer_feedback_created", table_name="answer_feedback")
    op.drop_table("answer_feedback")
