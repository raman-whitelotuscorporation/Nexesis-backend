"""Bounded semantic retrieval and conflict-aware upserts for durable user facts."""
from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy.exc import IntegrityError

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.db.models import User, UserMemory, UserMemorySetting
from sharedlib.embedding_client import embed_texts, is_embedding_circuit_open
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
    memory_terms,
    memory_text_is_safe,
    configure_memory_statement_timeout,
)

logger = logging.getLogger(__name__)
_DEFAULT_MAX_ACTIVE = 50
_DEFAULT_TOP_K = 8
_DEFAULT_TOKEN_BUDGET = 600
# Ceiling on stored facts per user; one central setting (default 50) shared by every memory code path.
_MAX_ACTIVE_HARD = max(1, int(getattr(settings, "USER_MEMORY_HARD_MAX", 50)))
_MAX_TOP_K_HARD = 50
_MAX_TOKEN_BUDGET = 4096
_EMBED_BATCH_SIZE = 32
_MIN_FACT_RELEVANCE = 0.20
_BACKFILL_TASK: asyncio.Task | None = None


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return min(maximum, max(minimum, value))


def _parse_datetime(value: str | None, fallback: datetime) -> datetime:
    if not value:
        return fallback
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return fallback
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _row_dict(row: UserMemory) -> dict[str, Any]:
    return {
        "id": int(row.id),
        "text": str(row.text or ""),
        "category": str(row.category or "other"),
        "source": str(row.source or "auto"),
        "canonical_key": row.canonical_key,
        "content_hash": row.content_hash,
        "embedding": list(row.embedding) if row.embedding is not None else None,
        "confidence": float(row.confidence) if row.confidence is not None else 0.5,
        "importance": float(row.importance) if row.importance is not None else 0.5,
        "importance_inputs": dict(row.importance_inputs or {}),
        "source_reference": dict(row.source_reference or {}),
        "valid_from": row.valid_from.isoformat() if row.valid_from else None,
        "valid_until": row.valid_until.isoformat() if row.valid_until else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "last_used_at": row.last_used_at.isoformat() if row.last_used_at else None,
    }


def _read_and_backfill_metadata_sync(tenant_id: str, user_id: str) -> dict[str, Any]:
    """Read no more than 50 active facts and lazily fill non-embedding metadata."""
    maximum = _bounded_int(settings.USER_MEMORY_MAX_ACTIVE, _DEFAULT_MAX_ACTIVE, 1, _MAX_ACTIVE_HARD)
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
                    UserMemory.tenant_id == User.tenant_id,
                    UserMemory.user_id == User.user_id,
                    UserMemory.is_active.is_(True),
                    (or_(UserMemorySetting.memory_enabled.is_(True), UserMemorySetting.memory_enabled.is_(None))
                     if settings.USER_MEMORY_ENABLED_DEFAULT else UserMemorySetting.memory_enabled.is_(True)),
                ),
            )
            .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
            .order_by(
                UserMemory.importance.desc().nullslast(),
                UserMemory.last_used_at.desc().nullslast(),
                UserMemory.created_at.desc(),
            )
            .limit(maximum)
        )
        result = db.execute(stmt).all()
        if not result:
            return {"exists": False, "enabled": False, "rows": []}
        enabled_value = result[0][0]
        enabled = settings.USER_MEMORY_ENABLED_DEFAULT if enabled_value is None else bool(enabled_value)
        if not enabled:
            return {"exists": True, "enabled": False, "rows": []}

        rows = [item[1] for item in result if item[1] is not None]
        seen_hashes: set[str] = set()
        seen_idempotency: set[str] = set()
        changed = False
        now = datetime.now(timezone.utc)
        for row in rows:
            canonical = canonical_memory_key(row.text)
            digest = memory_content_hash(row.text)
            if row.canonical_key != canonical[:200]:
                row.canonical_key = canonical[:200]
                changed = True
            if digest in seen_hashes:
                if row.content_hash is not None:
                    row.content_hash = None
                    changed = True
                if row.idempotency_key is not None:
                    row.idempotency_key = None
                    changed = True
            else:
                seen_hashes.add(digest)
                if row.content_hash != digest:
                    row.content_hash = digest
                    row.embedding = None
                    row.idempotency_key = None
                    changed = True
            if row.source_reference is None:
                row.source_reference = {"kind": "legacy_unattributed"}
                changed = True
            if row.confidence is None:
                row.confidence = 0.5
                changed = True
            if row.importance_inputs is None or row.importance is None:
                inputs, score = memory_importance_inputs(
                    confidence=float(row.confidence or 0.5),
                    repetition=1,
                    recency=1.0,
                    use_count=0,
                )
                row.importance_inputs = inputs
                row.importance = score
                changed = True
            if row.valid_from is None:
                row.valid_from = row.created_at or now
                changed = True
            if row.idempotency_key is not None:
                if row.idempotency_key in seen_idempotency:
                    row.idempotency_key = None
                    changed = True
                else:
                    seen_idempotency.add(row.idempotency_key)
            if row.idempotency_key is None and row.content_hash:
                candidate_key = memory_idempotency_key(
                    tenant_id, user_id, row.content_hash, row.source_reference,
                )
                if candidate_key not in seen_idempotency:
                    row.idempotency_key = candidate_key
                    seen_idempotency.add(candidate_key)
                    changed = True
        payload_rows = [_row_dict(row) for row in rows]
        if changed:
            db.commit()
        return {
            "exists": True,
            "enabled": True,
            "rows": payload_rows,
        }


def _store_backfill_embeddings_sync(
    tenant_id: str,
    user_id: str,
    embeddings_by_id: dict[int, list[float]],
) -> None:
    if not embeddings_by_id:
        return
    ids = list(embeddings_by_id)[:_MAX_ACTIVE_HARD]
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        result = db.execute(
            select(UserMemorySetting.memory_enabled, UserMemory)
            .select_from(User)
            .outerjoin(UserMemorySetting, and_(
                UserMemorySetting.tenant_id == User.tenant_id,
                UserMemorySetting.user_id == User.user_id,
            ))
            .join(UserMemory, and_(
                UserMemory.tenant_id == User.tenant_id,
                UserMemory.user_id == User.user_id,
                UserMemory.is_active.is_(True),
                UserMemory.id.in_(ids),
            ))
            .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
            .limit(_MAX_ACTIVE_HARD)
        ).all()
        if not result:
            return
        setting = result[0][0]
        enabled = settings.USER_MEMORY_ENABLED_DEFAULT if setting is None else bool(setting)
        if not enabled:
            return
        rows = [item[1] for item in result if item[1] is not None]
        changed = False
        for row in rows:
            vector = embeddings_by_id.get(int(row.id))
            if vector and row.embedding is None:
                row.embedding = vector
                changed = True
        if changed:
            db.commit()


async def _try_embed(
    texts: list[str], *, purpose: str, tenant_id: str, user_id: str,
) -> list[list[float]] | None:
    if not texts:
        return []
    try:
        timeout = min(3.0, max(1.0, float(settings.MEMORY_EMBEDDING_TIMEOUT_SECONDS)))
        return await asyncio.wait_for(
            embed_texts(
                texts,
                purpose=purpose,  # type: ignore[arg-type]
                tenant_id=tenant_id,
                user_id=user_id,
            ),
            timeout=timeout,
        )
    except Exception as exc:
        logger.warning(
            "semantic_memory_embedding_unavailable purpose=%s error_type=%s",
            purpose, type(exc).__name__,
        )
        return None


def _load_missing_embeddings_sync(tenant_id: str, user_id: str) -> list[tuple[int, str]]:
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        rows = db.execute(
            select(UserMemory.id, UserMemory.text)
            .select_from(User)
            .outerjoin(UserMemorySetting, and_(
                UserMemorySetting.tenant_id == User.tenant_id,
                UserMemorySetting.user_id == User.user_id,
            ))
            .join(UserMemory, and_(
                UserMemory.tenant_id == User.tenant_id,
                UserMemory.user_id == User.user_id,
                UserMemory.is_active.is_(True),
                UserMemory.embedding.is_(None),
            ))
            .where(
                User.tenant_id == tenant_id,
                User.user_id == user_id,
                User.is_active.is_(True),
                or_(
                    UserMemorySetting.memory_enabled.is_(True),
                    and_(UserMemorySetting.memory_enabled.is_(None), settings.USER_MEMORY_ENABLED_DEFAULT),
                ),
            )
            .order_by(UserMemory.importance.desc().nullslast(), UserMemory.created_at.desc())
            .limit(_EMBED_BATCH_SIZE)
        ).all()
    return [(int(row[0]), str(row[1] or "")[:1000]) for row in rows if row[1]]


async def _run_embedding_backfill(tenant_id: str, user_id: str) -> None:
    from package.app.agent.memory_service import _BACKGROUND_MEMORY_SEMAPHORE

    async with _BACKGROUND_MEMORY_SEMAPHORE:
        if is_embedding_circuit_open():
            return
        try:
            missing = await asyncio.to_thread(_load_missing_embeddings_sync, tenant_id, user_id)
            if not missing or is_embedding_circuit_open():
                return
            vectors = await _try_embed(
                [text for _fact_id, text in missing],
                purpose="passage", tenant_id=tenant_id, user_id=user_id,
            )
            if not vectors:
                return
            await asyncio.to_thread(
                _store_backfill_embeddings_sync,
                tenant_id,
                user_id,
                {fact_id: vector for (fact_id, _text), vector in zip(missing, vectors)},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("semantic_embedding_backfill_failed error_type=%s", type(exc).__name__)


def _schedule_embedding_backfill(tenant_id: str, user_id: str) -> None:
    global _BACKFILL_TASK
    from package.app.agent.memory_service import _BACKGROUND_MEMORY_SEMAPHORE

    if is_embedding_circuit_open() or _BACKGROUND_MEMORY_SEMAPHORE.locked():
        return
    if _BACKFILL_TASK is not None and not _BACKFILL_TASK.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _BACKFILL_TASK = loop.create_task(
        _run_embedding_backfill(tenant_id, user_id), name="semantic-memory-backfill",
    )


async def _load_rows_with_embeddings(tenant_id: str, user_id: str) -> list[dict[str, Any]]:
    loaded = await asyncio.to_thread(_read_and_backfill_metadata_sync, tenant_id, user_id)
    if not loaded.get("enabled"):
        return []
    rows = loaded.get("rows") or []
    if any(not row.get("embedding") and row.get("text") for row in rows):
        _schedule_embedding_backfill(tenant_id, user_id)
    return rows


def _recency_score(value: str | None, now: datetime) -> float:
    if not value:
        return 0.5
    try:
        created = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return 0.5
    age_days = max(0.0, (now - created).total_seconds() / 86400.0)
    return math.exp(-age_days / 180.0)


def _semantic_relevance_score(
    row: dict[str, Any], query_terms: frozenset[str], query_embedding: list[float] | None,
) -> float:
    fact_terms = memory_terms(row.get("text") or "")
    lexical = len(query_terms.intersection(fact_terms)) / max(1, len(query_terms)) if query_terms else 0.0
    fact_embedding = row.get("embedding")
    if query_embedding is not None and fact_embedding is not None:
        semantic = max(0.0, memory_cosine_similarity(query_embedding, fact_embedding))
        return 0.65 * semantic + 0.35 * lexical
    return lexical


def _semantic_score(
    row: dict[str, Any], query_terms: frozenset[str], query_embedding: list[float] | None,
    now: datetime,
) -> float:
    fact_terms = memory_terms(row.get("text") or "")
    lexical = len(query_terms.intersection(fact_terms)) / max(1, len(query_terms)) if query_terms else 0.0
    importance = min(1.0, max(0.0, float(row.get("importance") or 0.0)))
    recency = _recency_score(row.get("last_used_at") or row.get("created_at"), now)
    fact_embedding = row.get("embedding")
    if query_embedding is not None and fact_embedding is not None:
        cosine = memory_cosine_similarity(query_embedding, fact_embedding)
        semantic = max(0.0, cosine)
        return 0.65 * semantic + 0.20 * lexical + 0.10 * importance + 0.05 * recency
    return 0.65 * lexical + 0.20 * importance + 0.15 * recency


async def retrieve_semantic_facts(
    tenant_id: str,
    user_id: str,
    query: str,
    *,
    token_budget: int = _DEFAULT_TOKEN_BUDGET,
    top_k: int | None = None,
    query_embedding: list[float] | None = None,
) -> list[Any]:
    """Retrieve bounded, ranked facts; embeddings are optional and always fail open."""
    from package.app.agent.memory_contracts import SemanticFact

    if not settings.MEMORY_RETRIEVAL_ENABLED or not tenant_id or not user_id:
        return []
    budget = min(_MAX_TOKEN_BUDGET, max(0, int(token_budget or 0)))
    if budget <= 0:
        return []
    maximum = _bounded_int(settings.USER_MEMORY_MAX_ACTIVE, _DEFAULT_MAX_ACTIVE, 1, _MAX_ACTIVE_HARD)
    requested_top_k = top_k if top_k is not None else settings.MEMORY_SEMANTIC_TOP_K
    try:
        limit = min(maximum, _MAX_TOP_K_HARD, max(1, int(requested_top_k)))
    except (TypeError, ValueError):
        limit = _DEFAULT_TOP_K
    try:
        rows = await _load_rows_with_embeddings(tenant_id, user_id)
        if not rows:
            return []
        query_text = str(query or "")[:500]
        query_terms = memory_terms(query_text)
        now = datetime.now(timezone.utc)
        scored = [
            (_semantic_score(row, query_terms, query_embedding, now), row)
            for row in rows
        ]
        scored.sort(
            key=lambda item: (
                item[0],
                float(item[1].get("importance") or 0.0),
                str(item[1].get("created_at") or ""),
                int(item[1].get("id") or 0),
            ),
            reverse=True,
        )
        core = [
            item for item in scored
            if item[1].get("source") == "user" or float(item[1].get("importance") or 0.0) >= 0.80
        ]
        core.sort(
            key=lambda item: (
                item[1].get("source") == "user",
                float(item[1].get("importance") or 0.0),
                str(item[1].get("created_at") or ""),
                int(item[1].get("id") or 0),
            ),
            reverse=True,
        )
        selected_rows = [row for _score, row in core[:min(3, limit)]]
        selected_ids = {int(row["id"]) for row in selected_rows}
        if query_text:
            for score, row in scored:
                if len(selected_rows) >= limit:
                    break
                relevance = _semantic_relevance_score(row, query_terms, query_embedding)
                if int(row["id"]) in selected_ids or relevance < _MIN_FACT_RELEVANCE:
                    continue
                selected_rows.append(row)
                selected_ids.add(int(row["id"]))
        max_chars = budget * 4
        used_chars = 0
        selected = []
        for row in selected_rows:
            if len(selected) >= limit:
                break
            item_text = f"- [{row['category']}] {row['text']}"
            added_chars = len(item_text) + (1 if selected else 0)
            if used_chars + added_chars > max_chars:
                continue
            source_reference = memory_source_reference(row.get("source_reference"))
            source_reference["row_source"] = str(row.get("source") or "auto")
            source_reference["retrieval_score"] = _semantic_relevance_score(
                row, query_terms, query_embedding,
            ) if query_text else 0.0
            selected.append(SemanticFact(
                memory_id=str(row["id"]),
                canonical_key=canonical_memory_key(row["text"]),
                text=str(row["text"]),
                category=row["category"] if row["category"] in {"preference", "profile", "project", "other"} else "other",
                confidence=float(row.get("confidence") or 0.5),
                importance=float(row.get("importance") or 0.5),
                source_reference=source_reference,
                valid_from=row.get("valid_from"),
                valid_until=row.get("valid_until"),
            ))
            used_chars += added_chars
        return selected
    except Exception as exc:
        logger.warning("semantic_memory_retrieval_failed error_type=%s", type(exc).__name__)
        return []


def _upsert_semantic_fact_sync(
    tenant_id: str,
    user_id: str,
    fact: Any,
    embedding: list[float] | None,
) -> str:
    text = str(getattr(fact, "text", "") or "").strip()
    canonical = canonical_memory_key(text)
    digest = memory_content_hash(text)
    reference = memory_source_reference(getattr(fact, "source_reference", {}))
    source = "user" if str(reference.get("source") or "").lower() == "user" else "auto"
    incoming_authority = memory_authority(source, reference)
    confidence = min(1.0, max(0.0, float(getattr(fact, "confidence", 0.5))))
    now = datetime.now(timezone.utc)
    explicit_save = reference.get("authority") in {"explicit_user_correction", "user_source"}
    inputs, importance = memory_importance_inputs(
        explicit_save=explicit_save, confidence=confidence, repetition=1, recency=1.0, use_count=0,
    )
    idem = memory_idempotency_key(tenant_id, user_id, digest, reference)
    try:
        with get_sync_session() as db:
            configure_memory_statement_timeout(db)
            owner = db.execute(
                select(User.user_id, UserMemorySetting.memory_enabled)
                .select_from(User)
                .outerjoin(UserMemorySetting, and_(
                    UserMemorySetting.tenant_id == User.tenant_id,
                    UserMemorySetting.user_id == User.user_id,
                ))
                .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
                .limit(1)
                .with_for_update(of=User)
            ).first()
            if owner is None:
                return ""
            enabled = settings.USER_MEMORY_ENABLED_DEFAULT if owner[1] is None else bool(owner[1])
            if not enabled:
                return ""
            rows = db.execute(select(UserMemory).where(
                UserMemory.tenant_id == tenant_id,
                UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
            ).order_by(UserMemory.last_used_at.desc().nullslast(), UserMemory.created_at.desc()).limit(_MAX_ACTIVE_HARD)).scalars().all()
            seen_hashes: set[str] = set()
            seen_idempotency: set[str] = set()
            for row in rows:
                row_canonical = canonical_memory_key(row.text)
                row_hash = memory_content_hash(row.text)
                if row.canonical_key != row_canonical[:200]:
                    row.canonical_key = row_canonical[:200]
                if row_hash in seen_hashes:
                    row.content_hash = None
                    row.idempotency_key = None
                else:
                    seen_hashes.add(row_hash)
                    if row.content_hash != row_hash:
                        row.content_hash = row_hash
                        row.embedding = None
                        row.idempotency_key = None
                if row.source_reference is None:
                    row.source_reference = {"kind": "legacy_unattributed"}
                if row.valid_from is None:
                    row.valid_from = row.created_at or now
                if row.idempotency_key is not None:
                    if row.idempotency_key in seen_idempotency:
                        row.idempotency_key = None
                    else:
                        seen_idempotency.add(row.idempotency_key)
                if row.content_hash and row.idempotency_key is None:
                    candidate_key = memory_idempotency_key(
                        tenant_id, user_id, row.content_hash, row.source_reference,
                    )
                    if candidate_key not in seen_idempotency:
                        row.idempotency_key = candidate_key
                        seen_idempotency.add(candidate_key)

            for row in rows:
                if row.idempotency_key == idem:
                    db.commit()
                    return str(row.id)

            exact_matches = []
            semantic_matches = []
            for row in rows:
                if memory_fact_is_exact_duplicate(row.text, text):
                    exact_matches.append(row)
                    continue
                if embedding is None or row.embedding is None:
                    continue
                similarity = memory_cosine_similarity(embedding, row.embedding)
                if memory_can_supersede_single_valued(
                    row.text,
                    text,
                    existing_reference=row.source_reference or {},
                    incoming_reference=reference,
                    cosine_similarity=similarity,
                ):
                    semantic_matches.append((row, similarity))

            if exact_matches:
                exact_matches.sort(key=lambda row: (row.source == "user", row.importance or 0.0, row.id), reverse=True)
                existing = exact_matches[0]
                if existing.source == "auto":
                    old_inputs = dict(existing.importance_inputs or {})
                    repetition = min(20, max(1, int(old_inputs.get("repetition", 1))) + 1)
                    merged_inputs, merged_importance = memory_importance_inputs(
                        explicit_save=bool(old_inputs.get("explicit_save") or explicit_save),
                        confidence=max(float(existing.confidence or 0.0), confidence),
                        repetition=repetition,
                        recency=1.0,
                        use_count=int(old_inputs.get("use_count", 0)),
                    )
                    existing.importance_inputs = merged_inputs
                    existing.importance = max(float(existing.importance or 0.0), merged_importance)
                    existing.confidence = max(float(existing.confidence or 0.0), confidence)
                    existing.last_verified_at = now
                    existing.updated_at = now
                db.commit()
                return str(existing.id)

            if source == "auto" and not bool(reference.get("explicit_user_request")):
                tombstones = db.execute(select(UserMemory.source_reference).where(
                    UserMemory.tenant_id == tenant_id,
                    UserMemory.user_id == user_id,
                    UserMemory.content_hash == digest,
                    UserMemory.is_active.is_(False),
                ).order_by(UserMemory.updated_at.desc()).limit(_MAX_ACTIVE_HARD)).scalars().all()
                if any(memory_source_reference(item).get("deleted_by") == "user" for item in tombstones):
                    db.commit()
                    return ""
                legacy_inactive_rows = db.execute(select(UserMemory).where(
                    UserMemory.tenant_id == tenant_id,
                    UserMemory.user_id == user_id,
                    UserMemory.is_active.is_(False),
                ).order_by(UserMemory.updated_at.desc()).limit(_MAX_ACTIVE_HARD)).scalars().all()
                if any(
                    canonical_memory_key(item.text) == canonical
                    or memory_content_hash(item.text) == digest
                    for item in legacy_inactive_rows
                ):
                    db.commit()
                    return ""

            supersede_rows = []
            blocking_rows = []
            for row, similarity in semantic_matches:
                old_authority = memory_authority(
                    str(row.source or "auto"), memory_source_reference(row.source_reference),
                )
                if old_authority > incoming_authority or (source == "auto" and row.source == "user"):
                    blocking_rows.append(row)
                elif incoming_authority > old_authority:
                    supersede_rows.append(row)
            if blocking_rows:
                db.commit()
                return str(blocking_rows[0].id)

            for row in supersede_rows:
                row.valid_until = now
                row.is_active = False
                row.updated_at = now
                db.add(row)

            db.flush()
            remaining = [item for item in rows if item.is_active]
            maximum = _bounded_int(settings.USER_MEMORY_MAX_ACTIVE, _DEFAULT_MAX_ACTIVE, 1, _MAX_ACTIVE_HARD)
            if len(remaining) >= maximum:
                evictable = [item for item in remaining if item.source == "auto"]
                if not evictable:
                    db.rollback()
                    return ""
                victim = min(
                    evictable,
                    key=lambda item: (
                        float(item.importance or 0.0),
                        item.last_used_at or item.created_at or now,
                    ),
                )
                victim.valid_until = now
                victim.is_active = False
                victim.updated_at = now
                db.add(victim)

            row = UserMemory(
                tenant_id=tenant_id,
                user_id=user_id,
                text=text[:200],
                category=str(getattr(fact, "category", "other") or "other"),
                source=source,
                created_at=now,
                updated_at=now,
                last_used_at=None,
                is_active=True,
                canonical_key=canonical[:200],
                content_hash=digest,
                embedding=embedding,
                confidence=confidence,
                importance=importance,
                importance_inputs=inputs,
                valid_from=_parse_datetime(getattr(fact, "valid_from", None), now),
                valid_until=_parse_datetime(getattr(fact, "valid_until", None), now) if getattr(fact, "valid_until", None) else None,
                last_verified_at=now,
                source_reference=reference,
                idempotency_key=idem,
            )
            db.add(row)
            db.commit()
            return str(row.id)
    except IntegrityError:
        with get_sync_session() as db:
            existing = db.execute(select(UserMemory.id).where(
                UserMemory.tenant_id == tenant_id,
                UserMemory.user_id == user_id,
                UserMemory.is_active.is_(True),
                or_(UserMemory.content_hash == digest, UserMemory.idempotency_key == idem),
            ).limit(1)).scalar_one_or_none()
            return str(existing) if existing is not None else ""


def _memory_enabled_sync(tenant_id: str, user_id: str) -> bool:
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        row = db.execute(
            select(User.user_id, UserMemorySetting.memory_enabled)
            .select_from(User)
            .outerjoin(UserMemorySetting, and_(
                UserMemorySetting.tenant_id == User.tenant_id,
                UserMemorySetting.user_id == User.user_id,
            ))
            .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
            .limit(1)
        ).first()
        if row is None:
            return False
        return settings.USER_MEMORY_ENABLED_DEFAULT if row[1] is None else bool(row[1])


async def upsert_semantic_fact(tenant_id: str, user_id: str, fact: Any) -> str:
    """Insert or supersede a semantic fact using bounded lexical/vector candidates."""
    from package.app.agent.memory_contracts import SemanticFact

    if not tenant_id or not user_id or not isinstance(fact, SemanticFact):
        return ""
    text = str(fact.text or "").strip()
    if not text or not canonical_memory_key(text) or not memory_text_is_safe(text):
        return ""
    if str(fact.category) not in {"preference", "profile", "project", "other"}:
        return ""
    if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
        return ""
    embedding = None
    if settings.MEMORY_RETRIEVAL_ENABLED and not is_embedding_circuit_open():
        vectors = await _try_embed([text], purpose="passage", tenant_id=tenant_id, user_id=user_id)
        if vectors:
            embedding = vectors[0]
    try:
        return await asyncio.to_thread(_upsert_semantic_fact_sync, tenant_id, user_id, fact, embedding)
    except Exception as exc:
        logger.warning("semantic_memory_upsert_failed error_type=%s", type(exc).__name__)
        return ""
