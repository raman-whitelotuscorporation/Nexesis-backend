"""Persist post-turn memory/indexing work for retryable processing.

Revision ID: 0025
Revises: 0024
"""
from alembic import op

revision = "0025"
down_revision = "0024"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS memory_processing_jobs (
            id BIGSERIAL PRIMARY KEY,
            session_id VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
            tenant_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(64) NOT NULL,
            turn_key VARCHAR(64) NOT NULL,
            payload JSON NOT NULL DEFAULT '{}'::json,
            status VARCHAR(16) NOT NULL DEFAULT 'queued',
            attempts INTEGER NOT NULL DEFAULT 0,
            available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            locked_at TIMESTAMPTZ NULL,
            completed_at TIMESTAMPTZ NULL,
            last_error VARCHAR(500) NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CONSTRAINT uq_memory_processing_job_turn UNIQUE (tenant_id, user_id, session_id, turn_key),
            CONSTRAINT ck_memory_processing_jobs_status CHECK (status IN ('queued', 'running', 'completed', 'failed')),
            CONSTRAINT ck_memory_processing_jobs_attempts CHECK (attempts >= 0)
        )
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_memory_processing_jobs_session_id
        ON memory_processing_jobs (session_id)
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_memory_processing_jobs_ready
        ON memory_processing_jobs (status, available_at, created_at)
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_memory_processing_jobs_scope
        ON memory_processing_jobs (tenant_id, user_id, session_id)
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_memory_processing_jobs_terminal
        ON memory_processing_jobs (status, completed_at)
    """)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS memory_processing_jobs")
