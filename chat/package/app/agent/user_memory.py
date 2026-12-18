"""Scoped user-memory persistence and lexical retrieval helpers."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.orm import defer

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.db.models import User, UserMemory, UserMemorySetting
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
    memory_terms,
    memory_text_is_safe,
    configure_memory_statement_timeout,
)

logger = logging.getLogger(__name__)


def _active_scan_limit() -> int:
    """Rows scanned for de-duplication/eviction: every memory a user can have active."""
    return max(1, int(getattr(settings, "USER_MEMORY_HARD_MAX", 50)))
_ALLOWED_CATEGORIES = {"preference", "profile", "project", "other"}


def _normalise_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join("".join(ch for ch in value if ch.isprintable()).split())
    if not memory_text_is_safe(cleaned):
        return None
    return cleaned


def _category(value: Any) -> str | None:
    category = str(value or "").strip().lower()
    return category if category in _ALLOWED_CATEGORIES else None


def _memory_payload(row: UserMemory) -> dict[str, Any]:
    return {
        "id": int(row.id),
        "text": row.text,
        "category": row.category,
        "source": row.source,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def load_user_memory_context_sync(
    tenant_id: str, user_id: str, *, touch: bool = True, query: str = "",
) -> dict[str, Any]:
    """Read scoped user facts in one SELECT and fit rendered facts to the prompt budget."""
    if not tenant_id or not user_id:
        return {"enabled": False, "memories": [], "text": ""}
    now = datetime.now(timezone.utc)
    query_text = str(query or "")[:500]
    query_terms = memory_terms(query_text)
    try:
        with get_sync_session() as db:
            configure_memory_statement_timeout(db)
            stmt = (
                select(UserMemorySetting.memory_enabled, UserMemory)
                .select_from(User)
                .outerjoin(
                    UserMemorySetting,
                    and_(UserMemorySetting.tenant_id == User.tenant_id, UserMemorySetting.user_id == User.user_id),
                )
                .outerjoin(
                    UserMemory,
                    and_(
                        UserMemory.tenant_id == User.tenant_id, UserMemory.user_id == User.user_id,
                        UserMemory.is_active.is_(True),
                        (or_(UserMemorySetting.memory_enabled.is_(True), UserMemorySetting.memory_enabled.is_(None))
                         if settings.USER_MEMORY_ENABLED_DEFAULT else UserMemorySetting.memory_enabled.is_(True)),
                    ),
                )
                .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
                .order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc())
                .options(defer(UserMemory.embedding))
                .limit(
                    settings.USER_MEMORY_MAX_ACTIVE if query_text
                    else settings.USER_MEMORY_CONTEXT_MAX_ITEMS
                )
            )
            rows = db.execute(stmt).all()
            if not rows:
                return {"enabled": False, "memories": [], "text": ""}
            enabled_value = rows[0][0]
            enabled = settings.USER_MEMORY_ENABLED_DEFAULT if enabled_value is None else bool(enabled_value)
            memory_rows = [row[1] for row in rows if row[1] is not None] if enabled else []

            if query_text:
                def _rank_key(memory: UserMemory) -> tuple[int, bool]:
                    fact_terms = memory_terms(memory.text or "")
                    return len(query_terms.intersection(fact_terms)), memory.source == "user"

                memory_rows.sort(key=_rank_key, reverse=True)
                payload = []
                text_parts: list[str] = []
                used_chars = 0
                for memory in memory_rows:
                    if len(payload) >= settings.USER_MEMORY_CONTEXT_MAX_ITEMS:
                        break
                    item = _memory_payload(memory)
                    line = f"- [{item['category']}] {item['text']}"
                    extra_chars = len(line) + (1 if text_parts else 0)
                    if used_chars + extra_chars > settings.USER_MEMORY_CONTEXT_MAX_CHARS:
                        continue
                    payload.append(item)
                    text_parts.append(line)
                    used_chars += extra_chars
                text = "\n".join(text_parts)
                rendered_ids = [item["id"] for item in payload]
            else:
                payload = [_memory_payload(row) for row in memory_rows]
                full_text = "\n".join(f"- [{item['category']}] {item['text']}" for item in payload)
                text = full_text[:settings.USER_MEMORY_CONTEXT_MAX_CHARS]
                rendered_ids = []
                cursor = 0
                for index, item in enumerate(payload):
                    if index:
                        cursor += 1
                    line_length = len(f"- [{item['category']}] {item['text']}")
                    if cursor + line_length > len(text):
                        break
                    rendered_ids.append(item["id"])
                    cursor += line_length

            if touch and rendered_ids:
                threshold = now - timedelta(hours=1)
                rendered_set = set(rendered_ids)
                touch_ids = []
                for memory in memory_rows:
                    if int(memory.id) not in rendered_set:
                        continue
                    last_used_at = memory.last_used_at
                    if last_used_at is None:
                        touch_ids.append(int(memory.id))
                        continue
                    if last_used_at.tzinfo is None:
                        last_used_at = last_used_at.replace(tzinfo=timezone.utc)
                    if last_used_at < threshold:
                        touch_ids.append(int(memory.id))
                if touch_ids:
                    db.execute(
                        update(UserMemory)
                        .where(
                            UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
                            UserMemory.id.in_(touch_ids), UserMemory.is_active.is_(True),
                            or_(UserMemory.last_used_at.is_(None), UserMemory.last_used_at < threshold),
                        )
                        .values(last_used_at=now)
                    )
                    db.commit()
            return {"enabled": enabled, "memories": payload, "text": text}
    except Exception as exc:
        logger.warning("user_memory_context_load_failed error_type=%s", type(exc).__name__)
        return {"enabled": False, "memories": [], "text": ""}


def _apply_auto_operation(
    db, tenant_id: str, user_id: str, operation: dict[str, Any],
    embedding: list[float] | None = None,
) -> bool:
    op = str(operation.get("operation") or "").strip().lower()
    category = _category(operation.get("category"))
    text = _normalise_text(operation.get("text"))
    if op not in {"add", "update", "delete"}:
        return False

    if op == "delete":
        if operation.get("explicit_user_request") is not True:
            return False
        try:
            memory_id = int(operation.get("memory_id"))
        except (TypeError, ValueError):
            return False
        row = db.execute(select(UserMemory).where(
            UserMemory.id == memory_id, UserMemory.tenant_id == tenant_id,
            UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
        )).scalars().first()
        if row is None:
            return False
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
        return True

    if not text or not category:
        return False

    target = None
    if op == "update":
        try:
            memory_id = int(operation.get("memory_id"))
        except (TypeError, ValueError):
            return False
        target = db.execute(select(UserMemory).where(
            UserMemory.id == memory_id, UserMemory.tenant_id == tenant_id,
            UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
            UserMemory.source == "auto",
        ).limit(1)).scalars().first()
        if target is None:
            return False

    rows = db.execute(select(UserMemory).where(
        UserMemory.tenant_id == tenant_id,
        UserMemory.user_id == user_id,
        UserMemory.is_active.is_(True),
    ).order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc()).limit(_active_scan_limit())).scalars().all()

    now = datetime.now(timezone.utc)
    canonical = canonical_memory_key(text)
    digest = memory_content_hash(text)
    is_explicit = operation.get("explicit_user_request") is True
    confidence = 0.75
    pair = memory_subject_predicate(text)
    reference = memory_source_reference({
        "kind": "conversation_summary_extraction",
        "authority": "explicit_user_correction" if is_explicit or op == "update" else "direct_user_statement",
        "explicit_user_request": bool(is_explicit),
        **({"session_id": str(operation.get("session_id"))[:64]} if operation.get("session_id") else {}),
        **({"subject": pair[0], "predicate": pair[1]} if pair else {}),
    })
    incoming_authority = memory_authority("auto", reference)
    pair = memory_subject_predicate(text, reference)
    importance_inputs, importance = memory_importance_inputs(
        explicit_save=is_explicit, confidence=confidence, repetition=1, recency=1.0, use_count=0,
    )

    if not is_explicit:
        tombstones = db.execute(select(UserMemory.source_reference).where(
            UserMemory.tenant_id == tenant_id,
            UserMemory.user_id == user_id,
            UserMemory.content_hash == digest,
            UserMemory.is_active.is_(False),
        ).order_by(UserMemory.updated_at.desc()).limit(_active_scan_limit())).scalars().all()
        if any(memory_source_reference(item).get("deleted_by") == "user" for item in tombstones):
            return False

    matches: list[tuple[UserMemory, bool]] = []
    for existing in rows:
        exact = memory_fact_is_exact_duplicate(existing.text, text)
        if exact:
            if existing.source == "user":
                return False
            matches.append((existing, True))
            continue
        if (
            embedding is not None and existing.embedding is not None
            and existing.content_hash == memory_content_hash(existing.text)
        ):
            similarity = memory_cosine_similarity(embedding, existing.embedding)
            if memory_can_supersede_single_valued(
                existing.text,
                text,
                existing_reference=existing.source_reference or {},
                incoming_reference=reference,
                cosine_similarity=similarity,
            ):
                if existing.source == "user":
                    return False
                matches.append((existing, False))

    supersede = []
    for existing, exact in matches:
        if exact:
            old_inputs = dict(existing.importance_inputs or {})
            repetition = min(20, max(1, int(old_inputs.get("repetition", 1))) + 1)
            updated_inputs, updated_importance = memory_importance_inputs(
                explicit_save=bool(old_inputs.get("explicit_save") or is_explicit),
                confidence=max(float(existing.confidence or 0.0), confidence),
                repetition=repetition,
                recency=1.0,
                use_count=int(old_inputs.get("use_count", 0)),
            )
            existing.importance_inputs = updated_inputs
            existing.importance = max(float(existing.importance or 0.0), updated_importance)
            existing.confidence = max(float(existing.confidence or 0.0), confidence)
            existing.last_verified_at = now
            existing.updated_at = now
            db.add(existing)
            return True
        old_authority = memory_authority(
            str(existing.source or "auto"), memory_source_reference(existing.source_reference),
        )
        if old_authority > incoming_authority:
            return False
        if incoming_authority > old_authority:
            supersede.append(existing)

    for existing in supersede:
        existing.valid_until = now
        existing.is_active = False
        existing.updated_at = now
        db.add(existing)

    db.flush()
    count = int(db.execute(select(func.count(UserMemory.id)).where(
        UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id, UserMemory.is_active.is_(True),
    )).scalar_one() or 0)
    if count >= settings.USER_MEMORY_MAX_ACTIVE:
        oldest_auto = db.execute(select(UserMemory).where(
            UserMemory.tenant_id == tenant_id, UserMemory.user_id == user_id,
            UserMemory.is_active.is_(True), UserMemory.source == "auto",
        ).order_by(
            func.coalesce(UserMemory.importance, 0.0).asc(),
            func.coalesce(UserMemory.last_used_at, UserMemory.created_at).asc(),
        ).limit(1)).scalars().first()
        if oldest_auto is None:
            return False
        oldest_auto.valid_until = now
        oldest_auto.is_active = False
        oldest_auto.updated_at = now
        db.add(oldest_auto)

    db.add(UserMemory(
        tenant_id=tenant_id,
        user_id=user_id,
        text=text,
        category=category,
        source="auto",
        created_at=now,
        updated_at=now,
        is_active=True,
        canonical_key=canonical[:200],
        content_hash=digest,
        embedding=embedding,
        confidence=confidence,
        importance=importance,
        importance_inputs=importance_inputs,
        valid_from=now,
        valid_until=None,
        last_verified_at=now,
        source_reference=reference,
        idempotency_key=memory_idempotency_key(tenant_id, user_id, digest, reference),
    ))
    db.flush()
    return True


def apply_memory_operations_sync(tenant_id: str, user_id: str, operations: Any) -> int | None:
    """Validate and apply at most six model-proposed operations under user scope."""
    if not tenant_id or not user_id or not isinstance(operations, list):
        return 0
    bounded_operations = operations[:6]
    candidates: list[tuple[int, str]] = []
    for index, operation in enumerate(bounded_operations):
        if not isinstance(operation, dict) or str(operation.get("operation") or "").lower() not in {"add", "update"}:
            continue
        text = _normalise_text(operation.get("text"))
        if text:
            candidates.append((index, text))

    applied = 0
    try:
        with get_sync_session() as db:
            configure_memory_statement_timeout(db)
            state = db.execute(
                        select(User.user_id, UserMemorySetting.memory_enabled)
                        .select_from(User)
                        .outerjoin(UserMemorySetting, and_(
                            UserMemorySetting.tenant_id == User.tenant_id,
                            UserMemorySetting.user_id == User.user_id,
                        ))
                        .where(
                            User.tenant_id == tenant_id,
                            User.user_id == user_id,
                            User.is_active.is_(True),
                        )
                        .limit(1)
                    ).first()
            if state is None:
                return 0
            enabled = settings.USER_MEMORY_ENABLED_DEFAULT if state[1] is None else bool(state[1])
            if not enabled:
                return 0

        embeddings_by_index: dict[int, list[float]] = {}
        if candidates and settings.MEMORY_RETRIEVAL_ENABLED:
            try:
                vectors = asyncio.run(asyncio.wait_for(
                    embed_texts(
                        [text for _, text in candidates],
                        purpose="passage",
                        tenant_id=tenant_id,
                        user_id=user_id,
                    ),
                    timeout=min(3.0, max(1.0, float(settings.MEMORY_EMBEDDING_TIMEOUT_SECONDS))),
                ))
                embeddings_by_index = {
                    index: vector for (index, _), vector in zip(candidates, vectors)
                }
            except Exception as exc:
                logger.warning("user_memory_embedding_fallback error_type=%s", type(exc).__name__)

        with get_sync_session() as db:
            owner = db.execute(select(User.user_id).where(
                User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True),
            ).limit(1).with_for_update()).scalar_one_or_none()
            if owner is None:
                return 0
            setting = db.execute(select(UserMemorySetting.memory_enabled).where(
                UserMemorySetting.tenant_id == tenant_id, UserMemorySetting.user_id == user_id,
            )).scalar_one_or_none()
            enabled = settings.USER_MEMORY_ENABLED_DEFAULT if setting is None else bool(setting)
            if not enabled:
                return 0
            for index, operation in enumerate(bounded_operations):
                if isinstance(operation, dict) and _apply_auto_operation(
                    db, tenant_id, user_id, operation, embeddings_by_index.get(index),
                ):
                    applied += 1
            if applied:
                db.commit()
            else:
                db.rollback()
        if applied:
            logger.info("user_memory_auto_mutations tenant=%s user=%s count=%d", tenant_id, user_id, applied)
        return applied
    except Exception as exc:
        logger.warning("user_memory_auto_mutation_failed error_type=%s", type(exc).__name__)
        return None
