"""Notification center, RBAC and delivery logs."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


revision = "0002_notifications"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    # 0001 uses the live SQLAlchemy metadata. On a brand-new installation it
    # therefore already creates these tables; an older 0001 database does not.
    if "app_users" in inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        "app_users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(80), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("username"),
    )
    op.create_index("ix_app_users_username", "app_users", ["username"])
    op.create_index("ix_app_users_role", "app_users", ["role"])
    op.create_table(
        "app_sessions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("app_users.id"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("token_hash"),
    )
    op.create_index("ix_app_sessions_user_id", "app_sessions", ["user_id"])
    op.create_index("ix_app_sessions_token_hash", "app_sessions", ["token_hash"])
    op.create_index("ix_app_sessions_expires_at", "app_sessions", ["expires_at"])
    op.create_table(
        "notification_recipients",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("owner_user_id", sa.Integer(), sa.ForeignKey("app_users.id"), nullable=False),
        sa.Column("email", sa.String(160), nullable=False),
        sa.Column("student_id", sa.String(32), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("email"),
        sa.UniqueConstraint("student_id"),
    )
    op.create_index("ix_notification_recipients_owner_user_id", "notification_recipients", ["owner_user_id"])
    op.create_index("ix_notification_recipients_email", "notification_recipients", ["email"])
    op.create_index("ix_notification_recipients_student_id", "notification_recipients", ["student_id"])
    op.create_table(
        "portal_notices",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("external_id", sa.String(80), nullable=False),
        sa.Column("category", sa.String(160)),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("body_text", sa.Text(), nullable=False),
        sa.Column("source_url", sa.Text(), nullable=False),
        sa.Column("links", sa.JSON(), nullable=False),
        sa.Column("published_at", sa.DateTime(), nullable=False),
        sa.Column("discovered_at", sa.DateTime(), nullable=False),
        sa.Column("payload_hash", sa.String(64), nullable=False),
        sa.UniqueConstraint("source", "external_id", name="uq_portal_notice_source_external"),
    )
    op.create_index("ix_portal_notices_published_at", "portal_notices", ["published_at"])
    op.create_table(
        "crawl_runs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("fetched_count", sa.Integer(), nullable=False),
        sa.Column("inserted_count", sa.Integer(), nullable=False),
        sa.Column("queued_email_count", sa.Integer(), nullable=False),
        sa.Column("sent_email_count", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text()),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime()),
    )
    op.create_index("ix_crawl_runs_status", "crawl_runs", ["status"])
    op.create_index("ix_crawl_runs_started_at", "crawl_runs", ["started_at"])
    op.create_table(
        "notice_deliveries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("notice_id", sa.Integer(), sa.ForeignKey("portal_notices.id"), nullable=False),
        sa.Column("recipient_id", sa.Integer(), sa.ForeignKey("notification_recipients.id"), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.Text()),
        sa.Column("sent_at", sa.DateTime()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("notice_id", "recipient_id", name="uq_notice_delivery"),
    )
    op.create_index("ix_notice_deliveries_notice_id", "notice_deliveries", ["notice_id"])
    op.create_index("ix_notice_deliveries_recipient_id", "notice_deliveries", ["recipient_id"])
    op.create_index("ix_notice_deliveries_status", "notice_deliveries", ["status"])


def downgrade():
    if "app_users" not in inspect(op.get_bind()).get_table_names():
        return
    op.drop_table("notice_deliveries")
    op.drop_table("crawl_runs")
    op.drop_table("portal_notices")
    op.drop_table("notification_recipients")
    op.drop_table("app_sessions")
    op.drop_table("app_users")
