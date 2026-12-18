"""JWT-gateway mediated CRUD handlers for scoped saved user memories."""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import defer

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.base import BaseHandler
from sharedlib.db.models import User, UserMemory, UserMemorySetting
from sharedlib.responses import ServiceResponse
from sharedlib.embedding_client import embed_texts
from sharedlib.memory_text import (
    canonical_memory_key,
    memory_authority,
    memory_can_supersede_single_valued,
    memory_content_hash,
    memory_fact_is_exact_duplicate,
    memory_cosine_similarity,
    memory_idempotency_key,
    memory_importance_inputs,
    memory_source_reference,
    memory_subject_predicate,
    memory_text_is_safe,
)

logger = logging.getLogger(__name__)
_ALLOWED_CATEGORIES = {"preference", "profile", "project", "other"}


def _identity(request: dict) -> tuple[str, str] | None:
    tenant_id = str(request.get("tenant_id") or "default").strip()[:64]
    user_id = str(request.get("user_id") or "").strip()[:64]
    return (tenant_id, user_id) if tenant_id and user_id else None


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join("".join(ch for ch in value if ch.isprintable()).split())
    if not memory_text_is_safe(cleaned):
        return None
    return cleaned


def _clean_category(value: Any) -> str | None:
    value = str(value or "").strip().lower()
    return value if value in _ALLOWED_CATEGORIES else None


def _active_user(db, tenant_id: str, user_id: str) -> bool:
    return db.execute(select(User.user_id).where(
        User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True),
    ).limit(1).with_for_update()).scalar_one_or_none() is not None


def _memory_enabled(db, tenant_id: str, user_id: str) -> bool:
    configured = db.execute(select(UserMemorySetting.memory_enabled).where(
        UserMemorySetting.tenant_id == tenant_id,
        UserMemorySetting.user_id == user_id,
    ).limit(1)).scalar_one_or_none()
    return settings.USER_MEMORY_ENABLED_DEFAULT if configured is None else bool(configured)


def _payload(row: UserMemory) -> dict:
    return {
        "id": int(row.id), "text": row.text, "category": row.category, "source": row.source,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _make_room(db, tenant_id: str, user_id: str) -> int | None:
    count = int(db.execute(select(func.count(UserMemory.id)).where(
        UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
    )).scalar_one() or 0)
    if count < settings.USER_MEMORY_MAX_ACTIVE:
        return None
    oldest_auto = db.execute(select(UserMemory).where(
        UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
        UserMemory.is_active.is_(True), UserMemory.source == "auto",
    ).order_by(
        func.coalesce(UserMemory.importance, 0.0).asc(),
        func.coalesce(UserMemory.last_used_at, UserMemory.created_at).asc(),
    ).limit(1)).scalars().first()
    if oldest_auto is None:
        return -1
    now = datetime.now(timezone.utc)
    oldest_auto.valid_until = now
    oldest_auto.is_active = False
    oldest_auto.updated_at = now
    db.add(oldest_auto)
    return int(oldest_auto.id)


def _embed_text(text: str, tenant_id: str, user_id: str) -> list[float] | None:
    try:
        vectors = asyncio.run(asyncio.wait_for(
            embed_texts(
                [text[:1000]], purpose="passage", tenant_id=tenant_id, user_id=user_id,
            ),
            timeout=settings.MEMORY_EMBEDDING_TIMEOUT_SECONDS,
        ))
        return vectors[0] if vectors else None
    except Exception as exc:
        logger.warning("session_user_memory_embedding_fallback error_type=%s", type(exc).__name__)
        return None


def _user_fact_reference(text: str) -> dict:
    pair = memory_subject_predicate(text)
    return memory_source_reference({
        "kind": "user_memory_api",
        "source": "user",
        "authority": "user_source",
        **({"subject": pair[0], "predicate": pair[1]} if pair else {}),
    })


def _supersede_auto_conflicts(
    rows: list[UserMemory], text: str, embedding: list[float] | None, now: datetime,
) -> bool:
    """Retire lower-authority automatic facts only for exact single-value conflicts."""
    reference = _user_fact_reference(text)
    incoming_authority = memory_authority("user", reference)
    for existing in rows:
        if not existing.is_active or existing.source != "auto":
            continue
        if memory_fact_is_exact_duplicate(existing.text, text):
            continue
        if embedding is None or existing.embedding is None:
            continue
        similarity = memory_cosine_similarity(embedding, existing.embedding)
        if not memory_can_supersede_single_valued(
            existing.text,
            text,
            existing_reference=existing.source_reference or {},
            incoming_reference=reference,
            cosine_similarity=similarity,
        ):
            continue
        old_authority = memory_authority(str(existing.source or "auto"), existing.source_reference or {})
        if incoming_authority <= old_authority:
            continue
        existing.valid_until = now
        existing.is_active = False
        existing.updated_at = now
    return True


class UserMemoryGetHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_get"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        if not identity:
            return ServiceResponse(400, "Missing user identity")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            enabled = _memory_enabled(db, tenant_id, user_id)
            if not enabled:
                return ServiceResponse(200, {"memory_enabled": False, "memories": []})
            rows = db.execute(select(UserMemory).options(defer(UserMemory.embedding)).where(
                UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
            ).order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc()).limit(settings.USER_MEMORY_MAX_ACTIVE)).scalars().all()
            return ServiceResponse(200, {
                "memory_enabled": True,
                "memories": [_payload(row) for row in rows],
            })


class UserMemoryAddHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_add"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        text = _clean_text(request.get("text"))
        category = _clean_category(request.get("category"))
        if not identity or not text or not category:
            return ServiceResponse(400, "A valid memory text and category are required")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            if not _memory_enabled(db, tenant_id, user_id):
                return ServiceResponse(409, "Memory is disabled")
            active_rows = db.execute(select(UserMemory).where(
                UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
            ).order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc())
              .limit(min(int(settings.USER_MEMORY_HARD_MAX), max(1, int(settings.USER_MEMORY_MAX_ACTIVE))))).scalars().all()
            canonical_text = canonical_memory_key(text)
            for existing in active_rows:
                if canonical_memory_key(existing.text) == canonical_text:
                    return ServiceResponse(409, "That memory already exists")
            incoming_pair = memory_subject_predicate(text)
            embedding = _embed_text(text, tenant_id, user_id) if settings.MEMORY_RETRIEVAL_ENABLED and incoming_pair is not None and any(
                incoming_pair == memory_subject_predicate(row.text, row.source_reference or {})
                and row.embedding is not None for row in active_rows
            ) else None
            now = datetime.now(timezone.utc)
            if not _supersede_auto_conflicts(active_rows, text, embedding, now):
                return ServiceResponse(409, "That memory already exists")
            db.flush()
            evicted_id = _make_room(db, tenant_id, user_id)
            if evicted_id == -1:
                return ServiceResponse(409, "Memory limit reached; remove a saved memory before adding another")
            reference = _user_fact_reference(text)
            digest = memory_content_hash(text)
            inputs, importance = memory_importance_inputs(
                explicit_save=True, confidence=1.0, repetition=1, recency=1.0, use_count=0,
            )
            row = UserMemory(
                tenant_id=tenant_id, user_id=user_id, text=text, category=category, source="user",
                created_at=now, updated_at=now, is_active=True,
                canonical_key=canonical_text[:200], content_hash=digest, embedding=embedding,
                confidence=1.0, importance=importance, importance_inputs=inputs,
                valid_from=now, valid_until=None, last_verified_at=now,
                source_reference=reference,
                idempotency_key=memory_idempotency_key(tenant_id, user_id, digest, reference),
            )
            db.add(row)
            db.flush()
            payload = _payload(row)
            db.commit()
            logger.info("user_memory_created tenant=%s user=%s memory_id=%s replaced_auto=%s", tenant_id, user_id, row.id, bool(evicted_id))
            return ServiceResponse(201, payload)


class UserMemoryUpdateHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_update"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        text = _clean_text(request.get("text"))
        category = _clean_category(request.get("category"))
        try:
            memory_id = int(request.get("memory_id"))
        except (TypeError, ValueError):
            memory_id = 0
        if not identity or not memory_id or not text or not category:
            return ServiceResponse(400, "A valid memory id, text and category are required")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            if not _memory_enabled(db, tenant_id, user_id):
                return ServiceResponse(409, "Memory is disabled")
            row = db.execute(select(UserMemory).where(
                UserMemory.id == memory_id, UserMemory.tenant_id == tenant_id,
                UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
            ).limit(1)).scalars().first()
            if row is None:
                return ServiceResponse(404, "Memory not found")
            active_rows = db.execute(select(UserMemory).where(
                UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
            ).order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc())
              .limit(min(int(settings.USER_MEMORY_HARD_MAX), max(1, int(settings.USER_MEMORY_MAX_ACTIVE))))).scalars().all()
            other_rows = [existing for existing in active_rows if int(existing.id) != memory_id]
            canonical_text = canonical_memory_key(text)
            for existing in other_rows:
                if canonical_memory_key(existing.text) == canonical_text:
                    return ServiceResponse(409, "That memory already exists")
            incoming_pair = memory_subject_predicate(text)
            embedding = _embed_text(text, tenant_id, user_id) if settings.MEMORY_RETRIEVAL_ENABLED and incoming_pair is not None and any(
                incoming_pair == memory_subject_predicate(existing.text, existing.source_reference or {})
                and existing.embedding is not None for existing in other_rows
            ) else None
            now = datetime.now(timezone.utc)
            if not _supersede_auto_conflicts(other_rows, text, embedding, now):
                return ServiceResponse(409, "That memory already exists")
            db.flush()
            reference = _user_fact_reference(text)
            digest = memory_content_hash(text)
            previous_inputs = dict(row.importance_inputs or {})
            inputs, importance = memory_importance_inputs(
                explicit_save=True,
                confidence=1.0,
                repetition=min(20, max(1, int(previous_inputs.get("repetition", 1))) + 1),
                recency=1.0,
                use_count=int(previous_inputs.get("use_count", 0)),
            )
            row.text = text
            row.category = category
            row.source = "user"
            row.canonical_key = canonical_text[:200]
            row.content_hash = digest
            row.embedding = embedding
            row.confidence = 1.0
            row.importance = importance
            row.importance_inputs = inputs
            row.valid_from = row.valid_from or now
            row.valid_until = None
            row.last_verified_at = now
            row.source_reference = reference
            row.idempotency_key = memory_idempotency_key(tenant_id, user_id, digest, reference)
            row.updated_at = now
            db.add(row)
            payload = _payload(row)
            db.commit()
            logger.info("user_memory_updated tenant=%s user=%s memory_id=%s", tenant_id, user_id, memory_id)
            return ServiceResponse(200, payload)


class UserMemoryDeleteHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_delete"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        try:
            memory_id = int(request.get("memory_id"))
        except (TypeError, ValueError):
            memory_id = 0
        if not identity or not memory_id:
            return ServiceResponse(400, "Missing memory id")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            row = db.execute(select(UserMemory).where(
                UserMemory.id == memory_id, UserMemory.tenant_id == tenant_id,
                UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
            ).limit(1)).scalars().first()
            if row is None:
                return ServiceResponse(404, "Memory not found")
            deleted_at = datetime.now(timezone.utc)
            row.canonical_key = canonical_memory_key(row.text)[:200]
            row.content_hash = memory_content_hash(row.text)
            row.source_reference = memory_source_reference({
                **memory_source_reference(row.source_reference),
                "deleted_by": "user", "deleted_at": deleted_at.isoformat(),
            })
            row.valid_until = deleted_at
            row.is_active = False
            row.updated_at = deleted_at
            db.add(row)
            db.commit()
            logger.info("user_memory_deleted tenant=%s user=%s memory_id=%s", tenant_id, user_id, memory_id)
            return ServiceResponse(200, {"deleted_id": memory_id})


class UserMemoryClearHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_clear"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        if not identity:
            return ServiceResponse(400, "Missing user identity")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            rows = db.execute(select(UserMemory).where(
                UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
            ).order_by(UserMemory.created_at.desc()).limit(settings.USER_MEMORY_MAX_ACTIVE)).scalars().all()
            deleted_at = datetime.now(timezone.utc)
            for row in rows:
                row.canonical_key = canonical_memory_key(row.text)[:200]
                row.content_hash = memory_content_hash(row.text)
                row.source_reference = memory_source_reference({
                    **memory_source_reference(row.source_reference),
                    "deleted_by": "user", "deleted_at": deleted_at.isoformat(),
                })
                row.valid_until = deleted_at
                row.is_active = False
                row.updated_at = deleted_at
                db.add(row)
            deleted_count = len(rows)
            # Episodes, procedures and the semantic index of past messages are derived from the same
            # conversations: "clear" removes them too. (The chats themselves are not deleted.)
            for table in ("memory_episodes", "memory_procedures", "chat_message_embeddings"):
                try:
                    with db.begin_nested():
                        db.execute(text(f"DELETE FROM {table} WHERE tenant_id = :t AND user_id = :u"),
                                   {"t": tenant_id, "u": user_id})
                except Exception as exc:  # table absent before its migration (0022 / 0024): facts must still clear
                    logger.warning("user_memory_clear_derived_failed table=%s error_type=%s", table, type(exc).__name__)
            try:  # message snippets kept on finished post-turn jobs (rows written before the scrub existed)
                with db.begin_nested():
                    db.execute(text(
                        "UPDATE memory_processing_jobs SET payload = '{}'::json "
                        "WHERE tenant_id = :t AND user_id = :u AND status IN ('completed', 'failed')"
                    ), {"t": tenant_id, "u": user_id})
            except Exception as exc:  # table absent before migration 0025
                logger.warning("user_memory_clear_derived_failed table=memory_processing_jobs error_type=%s", type(exc).__name__)
            db.commit()
            logger.info("user_memory_cleared tenant=%s user=%s count=%d", tenant_id, user_id, deleted_count)
            return ServiceResponse(200, {"deleted_count": deleted_count})


class UserMemorySetEnabledHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_memory_set_enabled"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        enabled = request.get("enabled")
        if not identity or not isinstance(enabled, bool):
            return ServiceResponse(400, "A valid enabled flag is required")
        tenant_id, user_id = identity
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            row = db.execute(select(UserMemorySetting).where(
                UserMemorySetting.tenant_id == tenant_id, UserMemorySetting.user_id == user_id,
            )).scalars().first()
            now = datetime.now(timezone.utc)
            if row is None:
                row = UserMemorySetting(tenant_id=tenant_id, user_id=user_id, memory_enabled=enabled, updated_at=now)
            else:
                row.memory_enabled = enabled
                row.updated_at = now
            db.add(row)
            db.commit()
            logger.info("user_memory_setting_updated tenant=%s user=%s enabled=%s", tenant_id, user_id, enabled)
            return ServiceResponse(200, {"memory_enabled": enabled})


class UserProcedureReviewHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_procedure_review"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        if not identity:
            return ServiceResponse(400, "Missing user identity")
        tenant_id, user_id = identity
        if not settings.MEMORY_PROCEDURES_ENABLED:
            return ServiceResponse(200, {"procedures": []})
        try:
            limit = min(50, max(1, int(request.get("limit", 20))))
        except (TypeError, ValueError, OverflowError):
            limit = 20
        skill_id = str(request.get("skill_id") or "").strip()[:64]
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            enabled = db.execute(select(UserMemorySetting.memory_enabled).where(
                UserMemorySetting.tenant_id == tenant_id,
                UserMemorySetting.user_id == user_id,
            )).scalar_one_or_none()
            if not (settings.USER_MEMORY_ENABLED_DEFAULT if enabled is None else bool(enabled)):
                return ServiceResponse(200, {"procedures": []})
            statement = """
                SELECT skill_id, name, trigger_description, preconditions, steps,
                       required_capabilities, approval_policy, version, status,
                       supporting_episode_ids, created_at, updated_at
                FROM memory_procedures
                WHERE tenant_id = :tenant_id AND user_id = :user_id
                  AND EXISTS (
                      SELECT 1 FROM users AS owner
                      LEFT JOIN user_memory_settings AS memory_setting
                        ON memory_setting.tenant_id = owner.tenant_id
                       AND memory_setting.user_id = owner.user_id
                      WHERE owner.tenant_id = :tenant_id AND owner.user_id = :user_id
                        AND owner.is_active IS TRUE
                        AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                  )
            """
            params = {
                "tenant_id": tenant_id, "user_id": user_id, "limit": limit,
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            }
            if skill_id:
                statement += " AND skill_id = :skill_id"
                params["skill_id"] = skill_id
            statement += " ORDER BY updated_at DESC LIMIT :limit"
            rows = db.execute(text(statement), params).mappings().all()
            procedures = []
            for row in rows:
                procedures.append({
                    "skill_id": str(row["skill_id"]),
                    "name": str(row["name"]),
                    "trigger_description": str(row["trigger_description"]),
                    "preconditions": row["preconditions"] if isinstance(row["preconditions"], dict) else {},
                    "steps": row["steps"] if isinstance(row["steps"], list) else [],
                    "required_capabilities": row["required_capabilities"] if isinstance(row["required_capabilities"], list) else [],
                    "approval_policy": str(row["approval_policy"]),
                    "version": int(row["version"]),
                    "status": str(row["status"]),
                    "supporting_episode_ids": row["supporting_episode_ids"] if isinstance(row["supporting_episode_ids"], list) else [],
                    "created_at": row["created_at"].isoformat() if row["created_at"] else None,
                    "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
                })
            return ServiceResponse(200, {"procedures": procedures})


class UserProcedureActivateHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_procedure_activate"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        skill_id = str(request.get("skill_id") or "").strip()[:64]
        try:
            version = int(request.get("version"))
        except (TypeError, ValueError, OverflowError):
            version = 0
        if not identity or not skill_id or version < 1:
            return ServiceResponse(400, "A valid procedure id and version are required")
        tenant_id, user_id = identity
        if not settings.MEMORY_PROCEDURES_ENABLED:
            return ServiceResponse(409, "Procedural memory is disabled")
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            enabled = db.execute(select(UserMemorySetting.memory_enabled).where(
                UserMemorySetting.tenant_id == tenant_id,
                UserMemorySetting.user_id == user_id,
            )).scalar_one_or_none()
            if not (settings.USER_MEMORY_ENABLED_DEFAULT if enabled is None else bool(enabled)):
                return ServiceResponse(409, "Memory is disabled")
            row = db.execute(text("""
                SELECT status, required_capabilities, capability_schema_hashes, supporting_episode_ids
                FROM memory_procedures
                WHERE tenant_id = :tenant_id AND user_id = :user_id
                  AND skill_id = :skill_id AND version = :version
                  AND EXISTS (
                      SELECT 1 FROM users AS owner
                      LEFT JOIN user_memory_settings AS memory_setting
                        ON memory_setting.tenant_id = owner.tenant_id
                       AND memory_setting.user_id = owner.user_id
                      WHERE owner.tenant_id = :tenant_id AND owner.user_id = :user_id
                        AND owner.is_active IS TRUE
                        AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                  )
                FOR UPDATE
            """), {
                "tenant_id": tenant_id, "user_id": user_id,
                "skill_id": skill_id, "version": version,
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            }).mappings().first()
            if row is None:
                return ServiceResponse(404, "Procedure not found")
            capabilities = row["required_capabilities"] if isinstance(row["required_capabilities"], list) else []
            hashes = row["capability_schema_hashes"] if isinstance(row["capability_schema_hashes"], dict) else {}
            support = row["supporting_episode_ids"] if isinstance(row["supporting_episode_ids"], list) else []
            if row["status"] != "candidate":
                return ServiceResponse(409, "Only candidate procedures can be activated")
            if (
                len(set(str(value) for value in support)) < 2
                or not capabilities
                or len(capabilities) > 12
                or any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value) for value in capabilities)
                or set(hashes) != set(capabilities)
            ):
                return ServiceResponse(409, "Procedure does not have sufficient validated evidence")
            if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in hashes.values()):
                return ServiceResponse(409, "Procedure capability validation is incomplete")
            activated = db.execute(text("""
                UPDATE memory_procedures SET status = 'active', updated_at = NOW()
                WHERE tenant_id = :tenant_id AND user_id = :user_id
                  AND skill_id = :skill_id AND version = :version AND status = 'candidate'
                  AND EXISTS (
                      SELECT 1 FROM users AS owner
                      LEFT JOIN user_memory_settings AS memory_setting
                        ON memory_setting.tenant_id = owner.tenant_id
                       AND memory_setting.user_id = owner.user_id
                      WHERE owner.tenant_id = :tenant_id AND owner.user_id = :user_id
                        AND owner.is_active IS TRUE
                        AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                  )
            """), {
                "tenant_id": tenant_id, "user_id": user_id,
                "skill_id": skill_id, "version": version,
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            })
            if int(activated.rowcount or 0) != 1:
                return ServiceResponse(409, "Memory is disabled or the procedure changed")
            db.commit()
            return ServiceResponse(200, {"skill_id": skill_id, "version": version, "status": "active"})


class UserProcedureDeprecateHandler(BaseHandler):
    @staticmethod
    def name():
        return "user_procedure_deprecate"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        identity = _identity(request)
        skill_id = str(request.get("skill_id") or "").strip()[:64]
        try:
            version = int(request.get("version"))
        except (TypeError, ValueError, OverflowError):
            version = 0
        if not identity or not skill_id or version < 1:
            return ServiceResponse(400, "A valid procedure id and version are required")
        tenant_id, user_id = identity
        if not settings.MEMORY_PROCEDURES_ENABLED:
            return ServiceResponse(409, "Procedural memory is disabled")
        with get_sync_session() as db:
            if not _active_user(db, tenant_id, user_id):
                return ServiceResponse(404, "User not found")
            enabled = db.execute(select(UserMemorySetting.memory_enabled).where(
                UserMemorySetting.tenant_id == tenant_id,
                UserMemorySetting.user_id == user_id,
            ).limit(1)).scalar_one_or_none()
            if not (settings.USER_MEMORY_ENABLED_DEFAULT if enabled is None else bool(enabled)):
                return ServiceResponse(409, "Memory is disabled")
            result = db.execute(text("""
                UPDATE memory_procedures SET status = 'deprecated', updated_at = NOW()
                WHERE tenant_id = :tenant_id AND user_id = :user_id
                  AND skill_id = :skill_id AND version = :version
                  AND status IN ('candidate', 'active')
                RETURNING skill_id
            """), {
                "tenant_id": tenant_id, "user_id": user_id,
                "skill_id": skill_id, "version": version,
            }).first()
            if result is None:
                return ServiceResponse(404, "Procedure not found")
            db.commit()
            return ServiceResponse(200, {"skill_id": skill_id, "version": version, "status": "deprecated"})
