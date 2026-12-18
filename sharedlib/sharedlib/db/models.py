from datetime import datetime, timezone
import enum
from sqlalchemy import String, Integer, Text, DateTime, ForeignKey, Enum as SAEnum, BigInteger, Boolean, JSON, UniqueConstraint, Index, CheckConstraint, Float, LargeBinary, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import REAL
from sqlalchemy.dialects.postgresql import ARRAY

# Import enums from canonical location — keeps models.py as single source of truth
from sharedlib.enum.document import DocumentStatus
from sharedlib.enum.role import UserRole

# Re-export so existing imports like `from sharedlib.db.models import DocumentStatus` still work
__all__ = ["DocumentStatus", "UserRole", "Base", "User", "Organization", "OrganizationMembership", "OrganizationInvitation", "ChatSession", "ChatMessage", "Document", "DocumentFile", "DocumentUploadStaging", "ConversationSummary", "MemoryProcessingJob", "PendingActionRecord", "UserMemory", "UserMemorySetting"]


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        SAEnum(UserRole, name="userrole", create_type=False),
        default=UserRole.MEMBER,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    # Incremented whenever credentials or authorization state changes. Access JWTs
    # carry this value so the gateway can reject stale authorization claims.
    auth_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    avatar_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    timezone: Mapped[str] = mapped_column(String(64), nullable=False, default="UTC")
    timezone_source: Mapped[str] = mapped_column(String(30), nullable=False, default="unknown")
    timezone_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class Organization(Base):
    """A tenant-backed customer workspace."""
    __tablename__ = "organizations"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    # The UNIQUE constraint already creates the lookup index in PostgreSQL.
    slug: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    owner_user_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc), nullable=False
    )


class OrganizationMembership(Base):
    """One active organization membership per user in the current single-workspace model."""
    __tablename__ = "organization_memberships"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_org_membership_tenant_user"),
        UniqueConstraint("user_id", name="uq_org_membership_user"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("organizations.tenant_id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False, default=UserRole.MEMBER.value)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc), nullable=False
    )


class OrganizationInvitation(Base):
    """Single-use, expiring invitation. Only the SHA-256 token digest is stored."""
    __tablename__ = "organization_invitations"
    __table_args__ = (
        # Prevent duplicate live invitations when two admin requests race.
        # Expired/accepted rows remain available for audit and replacement.
        Index(
            "uq_organization_invitation_pending_email",
            "tenant_id",
            "email",
            unique=True,
            postgresql_where=text("accepted_at IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("organizations.tenant_id", ondelete="CASCADE"), index=True, nullable=False
    )
    email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default=UserRole.MEMBER.value)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    invited_by: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    user_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    messages: Mapped[list["ChatMessage"]] = relationship(
        "ChatMessage", back_populates="session", cascade="all, delete-orphan"
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    # Lineage for edit/regenerate branching (migration 0024); unused until that ships.
    parent_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="messages")


class PendingActionRecord(Base):
    """Durable, tenant-scoped approval and execution state for connector writes."""
    __tablename__ = "pending_actions"
    __table_args__ = (
        Index("ix_pending_actions_scope_status", "tenant_id", "user_id", "session_id", "status"),
        Index("ix_pending_actions_idempotency", "idempotency_key"),
        Index(
            "uq_pending_actions_active_idempotency",
            "idempotency_key",
            unique=True,
            postgresql_where=text("status IN ('executing', 'executed', 'unknown')"),
        ),
        CheckConstraint(
            "status IN ('pending', 'approved', 'executing', 'executed', 'cancelled', 'expired', 'failed', 'unknown')",
            name="ck_pending_actions_status",
        ),
    )

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), index=True, nullable=False
    )
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    tool_id: Mapped[str] = mapped_column(String(200), nullable=False)
    args: Mapped[dict] = mapped_column(JSON, nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[float] = mapped_column(Float, nullable=False)
    expires_at: Mapped[float] = mapped_column(Float, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", server_default="pending")
    resolved_entities: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    argument_provenance: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    requires_confirmation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default=text("true"))
    updated_at: Mapped[float] = mapped_column(Float, nullable=False)


class DocumentFile(Base):
    """Original uploaded binary for local PostgreSQL-backed document storage.

    Kept separate from Document so normal RAG metadata/list queries never load
    large BYTEA values. Production documents keep their original in S3 instead.
    """
    __tablename__ = "document_files"

    doc_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("documents.doc_id", ondelete="CASCADE"),
        primary_key=True,
    )
    file_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class DocumentUploadStaging(Base):
    """Short-lived PostgreSQL staging for a local upload awaiting RAG ingestion."""
    __tablename__ = "document_upload_staging"

    doc_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    file_data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )


class ConversationSummary(Base):
    """Bounded, per-session rolling context and durable working-state snapshot."""
    __tablename__ = "conversation_summaries"
    __table_args__ = (
        UniqueConstraint("session_id", "tenant_id", "user_id", name="uq_conversation_summary_scope"),
        Index("ix_conversation_summaries_tenant_user", "tenant_id", "user_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("chat_sessions.session_id", ondelete="CASCADE"),
        index=True, nullable=False,
    )
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    summary: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # JSON shape: {"message_id": int, "created_at": ISO-8601 string}.
    covers_through: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    memory_snapshot: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc), nullable=False,
    )


class MemoryProcessingJob(Base):
    """Durable, idempotent post-turn indexing and memory-consolidation job."""
    __tablename__ = "memory_processing_jobs"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", "session_id", "turn_key", name="uq_memory_processing_job_turn"),
        CheckConstraint("status IN ('queued', 'running', 'completed', 'failed')", name="ck_memory_processing_jobs_status"),
        CheckConstraint("attempts >= 0", name="ck_memory_processing_jobs_attempts"),
        Index("ix_memory_processing_jobs_session_id", "session_id"),
        Index("ix_memory_processing_jobs_ready", "status", "available_at", "created_at"),
        Index("ix_memory_processing_jobs_scope", "tenant_id", "user_id", "session_id"),
        Index("ix_memory_processing_jobs_terminal", "status", "completed_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), index=False, nullable=False
    )
    tenant_id: Mapped[str] = mapped_column(String(64), index=False, nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), index=False, nullable=False)
    turn_key: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued", server_default="queued")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class UserMemory(Base):
    """A user-controlled or automatically captured durable personal fact."""
    __tablename__ = "user_memories"
    __table_args__ = (
        CheckConstraint("category IN ('preference', 'profile', 'project', 'other')", name="ck_user_memories_category"),
        CheckConstraint("source IN ('auto', 'user')", name="ck_user_memories_source"),
        Index("ix_user_memories_scope_active", "tenant_id", "user_id", "is_active"),
        Index("ix_user_memories_scope_recent", "tenant_id", "user_id", "is_active", "last_used_at"),
        Index(
            "uq_user_memories_active_content_hash", "tenant_id", "user_id", "content_hash",
            unique=True, postgresql_where=text("is_active IS TRUE AND content_hash IS NOT NULL"),
        ),
        Index(
            "ix_user_memories_inactive_content_hash", "tenant_id", "user_id", "content_hash",
            postgresql_where=text("is_active IS FALSE AND content_hash IS NOT NULL"),
        ),
        Index(
            "uq_user_memories_active_idempotency", "tenant_id", "user_id", "idempotency_key",
            unique=True, postgresql_where=text("is_active IS TRUE AND idempotency_key IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    text: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(20), nullable=False)
    source: Mapped[str] = mapped_column(String(10), nullable=False, default="auto")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    canonical_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(ARRAY(REAL), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    importance: Mapped[float | None] = mapped_column(Float, nullable=True)
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_reference: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    importance_inputs: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")


class UserMemorySetting(Base):
    """Per-user opt-out switch; absence of a row means enabled by default."""
    __tablename__ = "user_memory_settings"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_user_memory_settings_scope"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    memory_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc), nullable=False
    )


class OAuthToken(Base):
    __tablename__ = "oauth_tokens"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", "provider", name="uq_oauth_tokens_tenant_user_provider"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True, nullable=False
    )
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    # Fernet-encrypted blobs stored as text
    access_token_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    refresh_token_enc: Mapped[str | None] = mapped_column(Text, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    scopes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class PluginPermission(Base):
    """
    Per-user permission overrides for plugin tools.
    Rows only exist when the default category policy is overridden.
    """
    __tablename__ = "plugin_permissions"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", "plugin_name", "tool_name", name="uq_plugin_permission_tenant_user_tool"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    # No cross-service FK to users: the session migration chain must be able
    # to create this table before the user service's migration chain runs.
    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    plugin_name: Mapped[str] = mapped_column(String(50), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    # One of: allow, deny, requires_confirmation
    result: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class ToolAuditLog(Base):
    """Immutable audit trail of every tool dispatch — success, error, and permission denied."""
    __tablename__ = "tool_audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    plugin_name: Mapped[str] = mapped_column(String(50), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    arguments_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_preview: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # One of: success, error, permission_denied
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )


class PluginConnection(Base):
    """Tracks which plugins each user has connected (OAuth or API key)."""
    __tablename__ = "plugin_connections"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", "plugin_name", name="uq_plugin_connection_tenant_user"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    # No cross-service FK to users: the session migration chain must be
    # independent of the user-owned table's creation order.
    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    plugin_name: Mapped[str] = mapped_column(String(50), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    connected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    disconnected_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Failure classification: grant_revoked | no_refresh_token | configuration_error
    # | provider_5xx | network_error. NULL means no known failure (connected or
    # explicitly disconnected). is_active=True with a transient reason means the
    # connection is valid but the provider was temporarily unreachable.
    auth_failure_reason: Mapped[str | None] = mapped_column(String(50), nullable=True)
    last_auth_failure_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Monotonic counter incremented on every reconnect or explicit disconnect.
    # Failure writes carry the generation they observed before the refresh and
    # use a conditional WHERE clause — stale failure writes are silently discarded.
    connection_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )


class WebhookEvent(Base):
    """Inbound webhook events from Jira, Slack, Teams, and other integrations."""
    __tablename__ = "webhook_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    user_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False, default="default")
    source: Mapped[str] = mapped_column(String(255), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(
        SAEnum(DocumentStatus, name="documentstatus", create_type=True),
        default=DocumentStatus.PENDING,
        nullable=False,
    )
    file_type: Mapped[str | None] = mapped_column(String(50), nullable=True)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(100), nullable=True)
    file_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    s3_key: Mapped[str | None] = mapped_column(String(500), nullable=True)
    # Admin-controlled visibility: when true, all active tenant members can use this document.
    company_visible: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
