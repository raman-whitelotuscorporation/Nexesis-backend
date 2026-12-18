"""Store local original document binaries in PostgreSQL.

Revision ID: 0020
Revises: 0019
"""
from alembic import op
import sqlalchemy as sa

revision = "0020"
down_revision = "0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("original_filename", sa.String(length=255), nullable=True))
    op.create_table(
        "document_files",
        sa.Column(
            "doc_id", sa.String(length=64),
            sa.ForeignKey("documents.doc_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("file_data", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )
    # Temporary DB staging lets REST API persist original bytes in PostgreSQL
    # before RAG creates the permanent document_files row. No original binary is
    # written to local disk or transmitted through RabbitMQ.
    op.create_table(
        "document_upload_staging",
        sa.Column("doc_id", sa.String(length=64), primary_key=True),
        sa.Column("file_data", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
    )


def downgrade() -> None:
    op.drop_table("document_upload_staging")
    op.drop_table("document_files")
    op.drop_column("documents", "original_filename")
