"""Remember when a chat title was set by the user so automatic titles never overwrite it."""
from alembic import op
import sqlalchemy as sa


revision = "0014_conversation_title_custom"
down_revision = "0013_conversation_memory"
branch_labels = None
depends_on = None


def upgrade():
    existing = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("chat_conversations")}
    if "title_custom" not in existing:
        op.add_column("chat_conversations",
                      sa.Column("title_custom", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade():
    op.drop_column("chat_conversations", "title_custom")
