"""Add user profile fields for the application-wide account."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


revision = "0004_user_profiles"
down_revision = "0003_class_schedule"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    columns = {column["name"] for column in inspect(bind).get_columns("app_users")}
    additions = {
        "full_name": sa.Column("full_name", sa.String(160), nullable=True),
        "email": sa.Column("email", sa.String(160), nullable=True),
        "student_id": sa.Column("student_id", sa.String(32), nullable=True),
        "program": sa.Column("program", sa.String(160), nullable=True),
        "updated_at": sa.Column("updated_at", sa.DateTime(), nullable=True),
    }
    for name, column in additions.items():
        if name not in columns:
            op.add_column("app_users", column)
    op.execute("UPDATE app_users SET program = 'Công nghệ thông tin' WHERE program IS NULL")
    op.execute("UPDATE app_users SET updated_at = created_at WHERE updated_at IS NULL")
    indexes = {index["name"] for index in inspect(bind).get_indexes("app_users")}
    if "ix_app_users_email" not in indexes:
        op.create_index("ix_app_users_email", "app_users", ["email"], unique=True)
    if "ix_app_users_student_id" not in indexes:
        op.create_index("ix_app_users_student_id", "app_users", ["student_id"], unique=True)


def downgrade():
    indexes = {index["name"] for index in inspect(op.get_bind()).get_indexes("app_users")}
    if "ix_app_users_student_id" in indexes:
        op.drop_index("ix_app_users_student_id", table_name="app_users")
    if "ix_app_users_email" in indexes:
        op.drop_index("ix_app_users_email", table_name="app_users")
    columns = {column["name"] for column in inspect(op.get_bind()).get_columns("app_users")}
    for name in ("updated_at", "program", "student_id", "email", "full_name"):
        if name in columns:
            op.drop_column("app_users", name)
