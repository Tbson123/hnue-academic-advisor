"""Keep attachment links and original page images with each queued document."""
from alembic import op
import sqlalchemy as sa


revision = "0011_ingest_source_structure"
down_revision = "0010_knowledge_ingest"
branch_labels = None
depends_on = None


def upgrade():
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("knowledge_ingest_jobs")}
    if "links" not in columns:
        op.add_column("knowledge_ingest_jobs", sa.Column("links", sa.JSON(), nullable=False, server_default="[]"))
    if "page_images" not in columns:
        op.add_column("knowledge_ingest_jobs", sa.Column("page_images", sa.JSON(), nullable=False, server_default="{}"))


def downgrade():
    op.drop_column("knowledge_ingest_jobs", "page_images")
    op.drop_column("knowledge_ingest_jobs", "links")
