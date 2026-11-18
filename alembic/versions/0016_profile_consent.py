"""Per-chat answer to 'use my Settings profile in this conversation?' — null until the person decides."""
from alembic import op
import sqlalchemy as sa


revision = "0016_profile_consent"
down_revision = "0015_chat_usage_events"
branch_labels = None
depends_on = None


def upgrade():
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("chat_conversations")}
    if "profile_consent" not in existing:
        op.add_column("chat_conversations", sa.Column("profile_consent", sa.Boolean(), nullable=True))


def downgrade():
    op.drop_column("chat_conversations", "profile_consent")
