"""Safe, tenant-scoped pending-action persistence and approval lifecycle.

Natural-language interpretation belongs to the agent LLM. This module stores and
transitions immutable, scoped action records; it does not classify user language.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Protocol

from package.app.settings import settings

logger = logging.getLogger(__name__)

class ActionAlreadyInProgress(RuntimeError):
    """An identical action already has an approved or uncertain execution state."""

    def __init__(self, status: str):
        self.status = str(status)
        super().__init__(f"An identical action already exists with status={self.status}")


ActionStatus = Literal[
    "pending", "approved", "executing", "executed", "cancelled", "expired", "failed", "unknown"
]
_TERMINAL_STATUSES = {"executed", "cancelled", "expired", "failed", "unknown"}
_ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "pending": {"approved", "cancelled", "expired"},
    "approved": {"executing", "cancelled", "expired"},
    "executing": {"executed", "failed", "unknown"},
}


class RedisLike(Protocol):
    async def get(self, name: str) -> Any: ...
    async def set(self, name: str, value: Any, ex: int | None = None,
                  nx: bool = False) -> Any: ...
    async def setex(self, name: str, time: int, value: Any) -> Any: ...
    async def sadd(self, name: str, *values: Any) -> Any: ...
    async def smembers(self, name: str) -> Any: ...
    async def srem(self, name: str, *values: Any) -> Any: ...
    async def expire(self, name: str, time: int) -> Any: ...
    async def delete(self, *names: str) -> Any: ...


@dataclass(slots=True)
class PendingAction:
    action_id: str
    session_id: str
    tenant_id: str
    user_id: str
    tool_id: str
    args: dict[str, Any]
    payload_hash: str
    created_at: float
    expires_at: float
    idempotency_key: str
    status: ActionStatus = "pending"
    resolved_entities: dict[str, dict[str, Any]] = field(default_factory=dict)
    argument_provenance: dict[str, str] = field(default_factory=dict)
    requires_confirmation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "PendingAction":
        required = {
            "action_id", "session_id", "tenant_id", "user_id", "tool_id",
            "args", "payload_hash", "created_at", "expires_at",
            "idempotency_key", "status",
        }
        if not isinstance(value, dict) or not required.issubset(value):
            raise ValueError("Malformed pending action record")
        args = value["args"]
        if not isinstance(args, dict):
            raise ValueError("Pending action arguments must be an object")
        status = value["status"]
        if status not in {"pending", "approved", "executing", "executed", "cancelled", "expired", "failed", "unknown"}:
            raise ValueError("Invalid pending action status")
        return cls(
            action_id=str(value["action_id"]),
            session_id=str(value["session_id"]),
            tenant_id=str(value["tenant_id"]),
            user_id=str(value["user_id"]),
            tool_id=str(value["tool_id"]),
            args=args,
            payload_hash=str(value["payload_hash"]),
            created_at=float(value["created_at"]),
            expires_at=float(value["expires_at"]),
            idempotency_key=str(value["idempotency_key"]),
            status=status,
            resolved_entities=(
                dict(value.get("resolved_entities") or {})
                if isinstance(value.get("resolved_entities") or {}, dict) else {}
            ),
            argument_provenance=(
                {str(k): str(v) for k, v in (value.get("argument_provenance") or {}).items()}
                if isinstance(value.get("argument_provenance") or {}, dict) else {}
            ),
            requires_confirmation=bool(value.get("requires_confirmation", True)),
        )


def canonical_json(value: Any) -> str:
    """Canonical JSON used to bind approval to the exact argument payload."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def payload_digest(args: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(args).encode("utf-8")).hexdigest()


def _identity_digest(tenant_id: str, user_id: str, session_id: str) -> str:
    identity = "\0".join((tenant_id, user_id, session_id))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


class PendingActionStore:
    """PostgreSQL-backed, tenant-scoped approval and execution state.

    The Redis argument is retained for source compatibility with existing callers,
    but pending-action correctness no longer depends on Redis availability. PostgreSQL
    is the source of truth; row locks serialize transitions and a partial unique index
    protects active idempotency claims. All blocking SQLAlchemy work is offloaded from
    the async agent event loop.
    """

    KEY_PREFIX = "nexesis:confirmation:v1"  # retained for compatibility/diagnostics

    def __init__(self, redis: RedisLike | None = None, ttl_seconds: int = 900,
                 clock: Callable[[], float] = time.time):
        if int(ttl_seconds) < 1:
            raise ValueError("Confirmation TTL must be a positive number of seconds")
        self.redis = redis  # intentionally not used for authoritative approval state
        self.ttl_seconds = int(ttl_seconds)
        self.clock = clock

    @staticmethod
    def _record_to_action(record: Any) -> PendingAction:
        return PendingAction(
            action_id=str(record.action_id),
            session_id=str(record.session_id),
            tenant_id=str(record.tenant_id),
            user_id=str(record.user_id),
            tool_id=str(record.tool_id),
            args=dict(record.args or {}),
            payload_hash=str(record.payload_hash),
            created_at=float(record.created_at),
            expires_at=float(record.expires_at),
            idempotency_key=str(record.idempotency_key),
            status=str(record.status),
            resolved_entities=dict(record.resolved_entities or {}),
            argument_provenance={
                str(key): str(value)
                for key, value in (record.argument_provenance or {}).items()
            },
            requires_confirmation=bool(record.requires_confirmation),
        )

    @staticmethod
    def _db_models() -> tuple[Any, Any, Any]:
        # Lazy imports avoid initializing the chat DB engine during module import.
        from package.app.db import get_sync_session
        from sharedlib.db.models import PendingActionRecord
        from sqlalchemy import text
        from sqlalchemy.exc import IntegrityError
        return get_sync_session, PendingActionRecord, (text, IntegrityError)

    async def create(self, *, tenant_id: str, user_id: str, session_id: str,
                     tool_id: str, args: dict[str, Any],
                     resolved_entities: dict[str, dict[str, Any]] | None = None,
                     argument_provenance: dict[str, str] | None = None,
                     requires_confirmation: bool = True) -> PendingAction:
        if not all((tenant_id, user_id, session_id, tool_id)):
            raise ValueError("Tenant, user, session and tool identities are required")
        if not isinstance(args, dict):
            raise ValueError("Action arguments must be a JSON object")
        args_copy = json.loads(canonical_json(args))
        resolved_copy = json.loads(canonical_json(resolved_entities or {}))
        provenance_copy = json.loads(canonical_json(argument_provenance or {}))
        now = float(self.clock())
        action = PendingAction(
            action_id=uuid.uuid4().hex,
            session_id=session_id,
            tenant_id=tenant_id,
            user_id=user_id,
            tool_id=tool_id,
            args=args_copy,
            payload_hash=payload_digest(args_copy),
            created_at=now,
            expires_at=now + self.ttl_seconds,
            idempotency_key="",
            status="pending",
            resolved_entities=resolved_copy,
            argument_provenance=provenance_copy,
            requires_confirmation=bool(requires_confirmation),
        )

        def _insert() -> PendingAction:
            get_sync_session, PendingActionRecord, imported = self._db_models()
            text, _IntegrityError = imported
            with get_sync_session() as db:
                # Serialize identical staging attempts in this scope. The lock key
                # includes tenant/user/session/tool/payload and never contains user data.
                scope_key = hashlib.sha256(
                    "\0".join((tenant_id, user_id, session_id, tool_id, action.payload_hash)).encode("utf-8")
                ).hexdigest()
                db.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:scope_key))"),
                    {"scope_key": scope_key},
                )
                # Reuse an identical live action instead of creating a second
                # confirmation card when the model retries or repeats a tool call.
                existing = (
                    db.query(PendingActionRecord)
                    .filter(
                        PendingActionRecord.tenant_id == tenant_id,
                        PendingActionRecord.user_id == user_id,
                        PendingActionRecord.session_id == session_id,
                        PendingActionRecord.tool_id == tool_id,
                        PendingActionRecord.payload_hash == action.payload_hash,
                        PendingActionRecord.status.in_(["pending", "approved", "executing", "unknown"]),
                        PendingActionRecord.expires_at > now,
                    )
                    .order_by(PendingActionRecord.created_at.desc())
                    .first()
                )
                if existing is not None:
                    existing_action = self._record_to_action(existing)
                    db.commit()
                    if existing_action.status in {"executing", "unknown"}:
                        raise ActionAlreadyInProgress(existing_action.status)
                    return existing_action
                # Expire abandoned approvals and prune old terminal records for this
                # scope. Never purge executing/unknown actions: those retain the
                # idempotency guard until an outcome is reconciled.
                db.query(PendingActionRecord).filter(
                    PendingActionRecord.tenant_id == tenant_id,
                    PendingActionRecord.user_id == user_id,
                    PendingActionRecord.session_id == session_id,
                    PendingActionRecord.status.in_(["pending", "approved"]),
                    PendingActionRecord.expires_at <= now,
                ).update(
                    {"status": "expired", "updated_at": now},
                    synchronize_session=False,
                )
                retention_cutoff = now - max(2 * self.ttl_seconds, 1800)
                db.query(PendingActionRecord).filter(
                    PendingActionRecord.tenant_id == tenant_id,
                    PendingActionRecord.user_id == user_id,
                    PendingActionRecord.session_id == session_id,
                    PendingActionRecord.status.in_(["executed", "cancelled", "expired", "failed"]),
                    PendingActionRecord.updated_at < retention_cutoff,
                ).delete(synchronize_session=False)

                # Reuse a provider idempotency key only after a definite, recorded
                # failure of the exact same payload in the same tenant/user/session.
                previous = (
                    db.query(PendingActionRecord)
                    .filter(
                        PendingActionRecord.tenant_id == tenant_id,
                        PendingActionRecord.user_id == user_id,
                        PendingActionRecord.session_id == session_id,
                        PendingActionRecord.tool_id == tool_id,
                        PendingActionRecord.payload_hash == action.payload_hash,
                        PendingActionRecord.status == "failed",
                        PendingActionRecord.expires_at > now,
                    )
                    .order_by(PendingActionRecord.created_at.desc())
                    .first()
                )
                action.idempotency_key = (
                    str(previous.idempotency_key)
                    if previous is not None
                    else f"{self.KEY_PREFIX}:execute:{uuid.uuid4().hex}"
                )
                db.add(PendingActionRecord(
                    action_id=action.action_id,
                    session_id=action.session_id,
                    tenant_id=action.tenant_id,
                    user_id=action.user_id,
                    tool_id=action.tool_id,
                    args=action.args,
                    payload_hash=action.payload_hash,
                    created_at=action.created_at,
                    expires_at=action.expires_at,
                    idempotency_key=action.idempotency_key,
                    status=action.status,
                    resolved_entities=action.resolved_entities,
                    argument_provenance=action.argument_provenance,
                    requires_confirmation=action.requires_confirmation,
                    updated_at=now,
                ))
                db.commit()
            return action

        return await asyncio.to_thread(_insert)

    async def get(self, action_id: str, *, tenant_id: str, user_id: str,
                  session_id: str) -> PendingAction | None:
        if not action_id or not all((tenant_id, user_id, session_id)):
            return None

        def _read() -> PendingAction | None:
            get_sync_session, PendingActionRecord, _ = self._db_models()
            with get_sync_session() as db:
                record = (
                    db.query(PendingActionRecord)
                    .filter(
                        PendingActionRecord.action_id == action_id,
                        PendingActionRecord.tenant_id == tenant_id,
                        PendingActionRecord.user_id == user_id,
                        PendingActionRecord.session_id == session_id,
                    )
                    .first()
                )
                if record is None:
                    return None
                action = self._record_to_action(record)
                if payload_digest(action.args) != action.payload_hash:
                    logger.error("pending_action_payload_integrity_failed action_id=%s", action_id)
                    return None
                return action

        return await asyncio.to_thread(_read)

    async def list_actions(self, *, tenant_id: str, user_id: str,
                           session_id: str, statuses: set[str] | None = None) -> list[PendingAction]:
        if not all((tenant_id, user_id, session_id)):
            return []
        allowed_statuses = set(statuses or {"pending"})
        valid_statuses = {"pending", "approved", "executing", "executed", "cancelled", "expired", "failed", "unknown"}
        if not allowed_statuses.issubset(valid_statuses):
            raise ValueError("Invalid pending-action status filter")
        now = float(self.clock())

        def _list() -> list[PendingAction]:
            get_sync_session, PendingActionRecord, _ = self._db_models()
            with get_sync_session() as db:
                records = (
                    db.query(PendingActionRecord)
                    .filter(
                        PendingActionRecord.tenant_id == tenant_id,
                        PendingActionRecord.user_id == user_id,
                        PendingActionRecord.session_id == session_id,
                        PendingActionRecord.status.in_(allowed_statuses | {"pending", "approved"}),
                    )
                    .with_for_update()
                    .all()
                )
                results: list[PendingAction] = []
                changed = False
                for record in records:
                    if record.status in {"pending", "approved"} and float(record.expires_at) <= now:
                        record.status = "expired"
                        record.updated_at = now
                        changed = True
                    elif (
                        record.status == "executing"
                        and float(record.updated_at) <= now - max(2 * self.ttl_seconds, 1800)
                    ):
                        # A worker may have died after the provider boundary. Mark
                        # the state uncertain; never make this action executable again.
                        record.status = "unknown"
                        record.updated_at = now
                        changed = True
                    action = self._record_to_action(record)
                    if payload_digest(action.args) != action.payload_hash:
                        logger.error("pending_action_payload_integrity_failed action_id=%s", action.action_id)
                        continue
                    if action.status in allowed_statuses:
                        results.append(action)
                if changed:
                    db.commit()
            return sorted(results, key=lambda item: (item.created_at, item.action_id))

        return await asyncio.to_thread(_list)

    async def list_pending(self, *, tenant_id: str, user_id: str,
                           session_id: str) -> list[PendingAction]:
        return await self.list_actions(
            tenant_id=tenant_id, user_id=user_id, session_id=session_id,
            statuses={"pending"},
        )

    async def set_status(self, action_id: str, status: ActionStatus, *,
                         tenant_id: str, user_id: str, session_id: str,
                         allowed_current: set[str] | None = None) -> PendingAction | None:
        valid_statuses = {"pending", "approved", "executing", "executed", "cancelled", "expired", "failed", "unknown"}
        if status not in valid_statuses:
            raise ValueError("Invalid pending action status")
        now = float(self.clock())

        def _transition() -> PendingAction | None:
            get_sync_session, PendingActionRecord, _ = self._db_models()
            with get_sync_session() as db:
                record = (
                    db.query(PendingActionRecord)
                    .filter(
                        PendingActionRecord.action_id == action_id,
                        PendingActionRecord.tenant_id == tenant_id,
                        PendingActionRecord.user_id == user_id,
                        PendingActionRecord.session_id == session_id,
                    )
                    .with_for_update()
                    .first()
                )
                if record is None:
                    return None
                if record.status in {"pending", "approved"} and float(record.expires_at) <= now:
                    if record.status != "expired":
                        record.status = "expired"
                        record.updated_at = now
                        db.commit()
                    return self._record_to_action(record) if status == "expired" else None
                if allowed_current is not None and record.status not in allowed_current:
                    return None
                permitted = _ALLOWED_TRANSITIONS.get(str(record.status), set())
                if status not in permitted:
                    if status == record.status:
                        return self._record_to_action(record)
                    return None
                record.status = status
                record.updated_at = now
                db.commit()
                return self._record_to_action(record)

        return await asyncio.to_thread(_transition)

    async def release_execution_claim(self, action: PendingAction) -> None:
        """No separate claim key exists; a definite `failed` state releases the DB guard.

        The partial unique idempotency index only covers executing/executed/unknown
        actions. Changing an action to failed therefore releases its claim atomically
        with the state transition. Keep this method for existing dispatch callers.
        """
        return None

    async def claim_for_execution(
        self, action_id: str, *, tenant_id: str, user_id: str,
        session_id: str, tool_id: str, args: dict[str, Any], payload_hash: str,
    ) -> PendingAction | None:
        """Atomically claim an approved action using a locked DB row and idempotency key."""
        request_hash = payload_digest(args)
        now = float(self.clock())

        def _claim() -> PendingAction | None:
            get_sync_session, PendingActionRecord, imported = self._db_models()
            text, IntegrityError = imported
            try:
                with get_sync_session() as db:
                    record = (
                        db.query(PendingActionRecord)
                        .filter(
                            PendingActionRecord.action_id == action_id,
                            PendingActionRecord.tenant_id == tenant_id,
                            PendingActionRecord.user_id == user_id,
                            PendingActionRecord.session_id == session_id,
                        )
                        .with_for_update()
                        .first()
                    )
                    if record is None:
                        return None
                    if record.status == "approved" and float(record.expires_at) <= now:
                        record.status = "expired"
                        record.updated_at = now
                        db.commit()
                        return None
                    if record.status != "approved":
                        return None
                    if record.tool_id != tool_id:
                        return None
                    stored_args = dict(record.args or {})
                    if not (
                        str(record.payload_hash) == payload_hash == request_hash
                        and canonical_json(stored_args) == canonical_json(args)
                    ):
                        return None

                    # Serialize attempts sharing a provider idempotency key, then
                    # refuse a second active/executed/uncertain claim. This avoids
                    # duplicate writes even when two approvals race concurrently.
                    db.execute(
                        text("SELECT pg_advisory_xact_lock(hashtext(:claim_key))"),
                        {"claim_key": str(record.idempotency_key)},
                    )
                    existing = (
                        db.query(PendingActionRecord.action_id)
                        .filter(
                            PendingActionRecord.idempotency_key == record.idempotency_key,
                            PendingActionRecord.action_id != action_id,
                            PendingActionRecord.status.in_(["executing", "executed", "unknown"]),
                        )
                        .first()
                    )
                    if existing is not None:
                        return None
                    record.status = "executing"
                    record.updated_at = now
                    db.commit()
                    return self._record_to_action(record)
            except IntegrityError:
                # The database's partial unique index is a final race guard.
                return None

        return await asyncio.to_thread(_claim)
