"""Optional account-owned fields for local form filling."""
from alembic import op
import sqlalchemy as sa


revision = "0008_form_profile"
down_revision = "0007_chat_history"
branch_labels = None
depends_on = None


def upgrade():
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("app_users")}
    if "form_profile" not in columns:
        op.add_column("app_users", sa.Column("form_profile", sa.JSON(), nullable=True))


def downgrade():
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("app_users")}
    if "form_profile" in columns:
        op.drop_column("app_users", "form_profile")
