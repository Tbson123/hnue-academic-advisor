"""Add Google identity binding to application users."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


revision = "0005_google_identity"
down_revision = "0004_user_profiles"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    columns = {column["name"] for column in inspect(bind).get_columns("app_users")}
    if "google_subject" not in columns:
        op.add_column("app_users", sa.Column("google_subject", sa.String(255), nullable=True))
    indexes = {index["name"] for index in inspect(bind).get_indexes("app_users")}
    if "ix_app_users_google_subject" not in indexes:
        op.create_index(
            "ix_app_users_google_subject",
            "app_users",
            ["google_subject"],
            unique=True,
        )


def downgrade():
    bind = op.get_bind()
    indexes = {index["name"] for index in inspect(bind).get_indexes("app_users")}
    if "ix_app_users_google_subject" in indexes:
        op.drop_index("ix_app_users_google_subject", table_name="app_users")
    columns = {column["name"] for column in inspect(bind).get_columns("app_users")}
    if "google_subject" in columns:
        op.drop_column("app_users", "google_subject")
