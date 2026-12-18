"""Index inactive memory hashes for bounded tombstone lookups.

Revision ID: 0023
Revises: 0022
"""
from alembic import op
import sqlalchemy as sa

revision = "0023"
down_revision = "0022"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_user_memories_inactive_content_hash",
        "user_memories",
        ["tenant_id", "user_id", "content_hash"],
        unique=False,
        postgresql_where=sa.text("is_active IS FALSE AND content_hash IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_user_memories_inactive_content_hash", table_name="user_memories")
