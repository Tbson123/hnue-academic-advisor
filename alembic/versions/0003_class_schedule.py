"""Persistent class schedule entries."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


revision = "0003_class_schedule"
down_revision = "0002_notifications"
branch_labels = None
depends_on = None


def upgrade():
    if "class_schedule_entries" in inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "class_schedule_entries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner_key", sa.String(100), nullable=False),
        sa.Column("course_name", sa.String(240), nullable=False),
        sa.Column("course_code", sa.String(40), nullable=False),
        sa.Column("class_code", sa.String(120)),
        sa.Column("room", sa.String(120)),
        sa.Column("instructor", sa.String(180)),
        sa.Column("instructor_email", sa.String(180)),
        sa.Column("starts_at", sa.DateTime(), nullable=False),
        sa.Column("ends_at", sa.DateTime(), nullable=False),
        sa.Column("period_start", sa.Integer()),
        sa.Column("period_end", sa.Integer()),
        sa.Column("source", sa.String(24), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint(
            "owner_key", "course_code", "class_code", "starts_at",
            name="uq_class_schedule_owner_class_start",
        ),
    )
    op.create_index("ix_class_schedule_entries_owner_key", "class_schedule_entries", ["owner_key"])
    op.create_index("ix_class_schedule_entries_course_code", "class_schedule_entries", ["course_code"])
    op.create_index("ix_class_schedule_entries_starts_at", "class_schedule_entries", ["starts_at"])


def downgrade():
    if "class_schedule_entries" in inspect(op.get_bind()).get_table_names():
        op.drop_table("class_schedule_entries")
