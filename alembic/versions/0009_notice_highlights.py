"""Notice category, one card per duplicate post, and source-sentence highlights."""
from datetime import timedelta
import re

from alembic import op
import sqlalchemy as sa


revision = "0009_notice_highlights"
down_revision = "0008_form_profile"
branch_labels = None
depends_on = None

LABELS = {1013: "Quy chế - quy định", 1014: "Học phí - học bổng"}


def _normalized(title):
    return " ".join((title or "").strip("﻿ ").casefold().split())


def upgrade():
    bind = op.get_bind()
    columns = {column["name"] for column in sa.inspect(bind).get_columns("portal_notices")}
    if "category_id" not in columns:
        op.add_column("portal_notices", sa.Column("category_id", sa.Integer(), nullable=True))
        op.create_index("ix_portal_notices_category_id", "portal_notices", ["category_id"])
    if "label" not in columns:
        op.add_column("portal_notices", sa.Column("label", sa.String(60), nullable=True))
    if "duplicate_of_id" not in columns:
        op.add_column("portal_notices", sa.Column("duplicate_of_id", sa.Integer(), sa.ForeignKey("portal_notices.id"), nullable=True))
        op.create_index("ix_portal_notices_duplicate_of_id", "portal_notices", ["duplicate_of_id"])
    if "highlights" not in columns:
        op.add_column("portal_notices", sa.Column("highlights", sa.JSON(), nullable=True))
    if "highlight_mode" not in columns:
        op.add_column("portal_notices", sa.Column("highlight_mode", sa.String(16), nullable=False, server_default="PENDING"))
    table = sa.table("portal_notices", sa.column("id", sa.Integer), sa.column("source_url", sa.Text), sa.column("title", sa.String),
                     sa.column("published_at", sa.DateTime), sa.column("category_id", sa.Integer), sa.column("label", sa.String),
                     sa.column("duplicate_of_id", sa.Integer))
    rows = bind.execute(sa.select(table.c.id, table.c.source_url, table.c.title, table.c.published_at).order_by(table.c.published_at, table.c.id)).all()
    primary = {}
    labels = {}
    for row in rows:
        match = re.search(r"/(\d+)/[^/]*$", row.source_url or "")
        category_id = int(match.group(1)) if match else None
        key = _normalized(row.title)
        first = primary.get(key)
        duplicate_of = first[0] if first and row.published_at - first[1] <= timedelta(days=7) else None
        if duplicate_of is None:
            primary[key] = (row.id, row.published_at)
        target = duplicate_of or row.id
        if category_id in LABELS:
            labels[target] = LABELS[category_id]
        bind.execute(table.update().where(table.c.id == row.id).values(category_id=category_id, duplicate_of_id=duplicate_of))
    for notice_id, label in labels.items():
        bind.execute(table.update().where(table.c.id == notice_id).values(label=label))


def downgrade():
    op.drop_index("ix_portal_notices_duplicate_of_id", table_name="portal_notices")
    op.drop_index("ix_portal_notices_category_id", table_name="portal_notices")
    for column in ("highlight_mode", "highlights", "duplicate_of_id", "label", "category_id"):
        op.drop_column("portal_notices", column)
