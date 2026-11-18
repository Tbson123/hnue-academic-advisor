"""Account-owned transcripts with stable row IDs and immutable revisions."""
from alembic import op
import sqlalchemy as sa

revision = "0006_user_transcripts"
down_revision = "0005_google_identity"
branch_labels = None
depends_on = None


def upgrade():
    # Initial migration creates current metadata on a fresh installation.
    existing = set(sa.inspect(op.get_bind()).get_table_names())
    if "user_transcripts" not in existing:
        op.create_table("user_transcripts", sa.Column("id", sa.Integer, primary_key=True),
                        sa.Column("owner_user_id", sa.Integer, sa.ForeignKey("app_users.id"), nullable=False, unique=True),
                        sa.Column("version", sa.Integer, nullable=False))
    if "user_transcript_rows" not in existing:
        op.create_table("user_transcript_rows", sa.Column("id", sa.String(32), primary_key=True),
                        sa.Column("transcript_id", sa.Integer, sa.ForeignKey("user_transcripts.id"), nullable=False),
                        sa.Column("position", sa.Integer, nullable=False), sa.Column("payload", sa.JSON, nullable=False))
        op.create_index("ix_user_transcript_rows_transcript_id", "user_transcript_rows", ["transcript_id"])
    if "user_transcript_revisions" not in existing:
        op.create_table("user_transcript_revisions", sa.Column("id", sa.Integer, primary_key=True),
                        sa.Column("transcript_id", sa.Integer, sa.ForeignKey("user_transcripts.id"), nullable=False),
                        sa.Column("version", sa.Integer, nullable=False), sa.Column("operation", sa.String(40), nullable=False),
                        sa.Column("rows", sa.JSON, nullable=False), sa.Column("created_at", sa.DateTime, nullable=False),
                        sa.UniqueConstraint("transcript_id", "version", name="uq_transcript_revision"))
        op.create_index("ix_user_transcript_revisions_transcript_id", "user_transcript_revisions", ["transcript_id"])


def downgrade():
    op.drop_table("user_transcript_revisions")
    op.drop_table("user_transcript_rows")
    op.drop_table("user_transcripts")
