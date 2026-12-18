"""Add per-message embeddings for in-conversation retrieval, plus message lineage.

Revision ID: 0024
Revises: 0023

* chat_message_embeddings: one 384-dim vector per indexed chat message so older
  turns that fell out of the context window can be retrieved by meaning.
  Scoped by tenant/user/session; rows cascade-delete with their message.
* chat_messages.parent_id: lineage for edit/regenerate branching (nullable,
  unused until the branching feature ships, so it needs no backfill).
"""
from alembic import op

revision = "0024"
down_revision = "0023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE IF NOT EXISTS chat_message_embeddings (
            message_id INTEGER PRIMARY KEY REFERENCES chat_messages(id) ON DELETE CASCADE,
            session_id VARCHAR(64) NOT NULL,
            tenant_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(64) NOT NULL,
            role VARCHAR(20) NOT NULL,
            embedding vector(384) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_chat_message_embeddings_scope
        ON chat_message_embeddings (tenant_id, user_id, session_id, message_id)
    """)
    op.execute("ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS parent_id INTEGER NULL")
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_chat_messages_session_id_id
        ON chat_messages (session_id, id)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chat_messages_session_id_id")
    op.execute("ALTER TABLE chat_messages DROP COLUMN IF EXISTS parent_id")
    op.execute("DROP TABLE IF EXISTS chat_message_embeddings")
    # The vector extension is shared with RAG and must not be dropped here.
