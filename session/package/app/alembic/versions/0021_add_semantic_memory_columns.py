"""Add nullable semantic metadata to saved user memories.

Revision ID: 0021
Revises: 0020
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0021"
down_revision = "0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("user_memories", sa.Column("canonical_key", sa.String(length=200), nullable=True))
    op.add_column("user_memories", sa.Column("content_hash", sa.String(length=64), nullable=True))
    op.add_column("user_memories", sa.Column("embedding", postgresql.ARRAY(sa.REAL()), nullable=True))
    op.add_column("user_memories", sa.Column("confidence", sa.Float(), nullable=True))
    op.add_column("user_memories", sa.Column("importance", sa.Float(), nullable=True))
    op.add_column("user_memories", sa.Column("valid_from", sa.DateTime(timezone=True), nullable=True))
    op.add_column("user_memories", sa.Column("valid_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column("user_memories", sa.Column("last_verified_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("user_memories", sa.Column("source_reference", sa.JSON(), nullable=True))
    op.add_column("user_memories", sa.Column("idempotency_key", sa.String(length=64), nullable=True))
    op.add_column("user_memories", sa.Column("importance_inputs", sa.JSON(), nullable=True))
    op.create_index(
        "uq_user_memories_active_content_hash",
        "user_memories",
        ["tenant_id", "user_id", "content_hash"],
        unique=True,
        postgresql_where=sa.text("is_active IS TRUE AND content_hash IS NOT NULL"),
    )
    op.create_index(
        "uq_user_memories_active_idempotency",
        "user_memories",
        ["tenant_id", "user_id", "idempotency_key"],
        unique=True,
        postgresql_where=sa.text("is_active IS TRUE AND idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_user_memories_active_idempotency", table_name="user_memories")
    op.drop_index("uq_user_memories_active_content_hash", table_name="user_memories")
    op.drop_column("user_memories", "importance_inputs")
    op.drop_column("user_memories", "idempotency_key")
    op.drop_column("user_memories", "source_reference")
    op.drop_column("user_memories", "last_verified_at")
    op.drop_column("user_memories", "valid_until")
    op.drop_column("user_memories", "valid_from")
    op.drop_column("user_memories", "importance")
    op.drop_column("user_memories", "confidence")
    op.drop_column("user_memories", "embedding")
    op.drop_column("user_memories", "content_hash")
    op.drop_column("user_memories", "canonical_key")
