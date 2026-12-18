"""Add bounded episodic memory and the procedural-memory storage contract.

Revision ID: 0022
Revises: 0021
"""
from alembic import op

revision = "0022"
down_revision = "0021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("""
        CREATE TABLE memory_episodes (
            episode_row_id BIGSERIAL PRIMARY KEY,
            episode_id VARCHAR(64) NOT NULL,
            tenant_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(64) NOT NULL,
            session_id VARCHAR(64) NOT NULL,
            idempotency_key VARCHAR(64) NOT NULL,
            objective VARCHAR(300) NOT NULL,
            event_summary VARCHAR(500) NOT NULL,
            outcome VARCHAR(16) NOT NULL,
            entity_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
            capability_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
            occurred_at TIMESTAMPTZ NOT NULL,
            retention_until TIMESTAMPTZ NOT NULL,
            source_reference JSONB NOT NULL DEFAULT '{}'::jsonb,
            embedding vector(384),
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CONSTRAINT ck_memory_episodes_outcome
                CHECK (outcome IN ('success', 'partial', 'failed', 'unknown')),
            CONSTRAINT uq_memory_episodes_scope_idempotency
                UNIQUE (tenant_id, user_id, idempotency_key),
            CONSTRAINT uq_memory_episodes_scope_episode
                UNIQUE (tenant_id, user_id, episode_id),
            CONSTRAINT fk_memory_episodes_user
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
    """)
    op.execute("""
        CREATE INDEX ix_memory_episodes_scope_occurred
        ON memory_episodes (tenant_id, user_id, occurred_at DESC)
    """)
    op.execute("""
        CREATE INDEX ix_memory_episodes_scope_retention
        ON memory_episodes (tenant_id, user_id, retention_until)
    """)
    op.execute("""
        CREATE TABLE memory_procedures (
            procedure_row_id BIGSERIAL PRIMARY KEY,
            skill_id VARCHAR(64) NOT NULL,
            tenant_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(64) NOT NULL,
            name VARCHAR(200) NOT NULL,
            trigger_description VARCHAR(500) NOT NULL,
            preconditions JSONB NOT NULL DEFAULT '{}'::jsonb,
            steps JSONB NOT NULL DEFAULT '[]'::jsonb,
            required_capabilities JSONB NOT NULL DEFAULT '[]'::jsonb,
            capability_schema_hashes JSONB NOT NULL DEFAULT '{}'::jsonb,
            approval_policy VARCHAR(80) NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            status VARCHAR(16) NOT NULL DEFAULT 'candidate',
            supporting_episode_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CONSTRAINT ck_memory_procedures_status
                CHECK (status IN ('candidate', 'active', 'deprecated')),
            CONSTRAINT uq_memory_procedures_scope_version
                UNIQUE (tenant_id, user_id, skill_id, version),
            CONSTRAINT fk_memory_procedures_user
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        )
    """)
    op.execute("""
        CREATE INDEX ix_memory_procedures_scope_status
        ON memory_procedures (tenant_id, user_id, status)
    """)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS memory_procedures")
    op.execute("DROP TABLE IF EXISTS memory_episodes")
    # The vector extension is shared with RAG and must not be dropped here.
