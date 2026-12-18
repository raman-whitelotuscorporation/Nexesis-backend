"""Bounded episodic memory built only from completed working-memory ledger entries."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, text

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.db.models import User, UserMemorySetting
from sharedlib.embedding_client import embed_texts
from sharedlib.memory_text import configure_memory_statement_timeout, memory_text_is_safe, memory_terms

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW = 500
_DEFAULT_TOP_K = 3
_DEFAULT_RETENTION_DAYS = 180
_MAX_WINDOW = 500
_MAX_TOP_K = 20
_MAX_COMPACTION_ROWS = 100
_MAX_CAPABILITIES = 24
_MAX_ENTITY_REFS = 50
_CAPABILITY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_ENTITY_KEY_RE = re.compile(r"^(id|key|ticket|issue|task|record|document|contact|account|email|message|thread|event|file|channel|message_id|thread_id|event_id|file_id|channel_id)$")


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        parsed = default
    return min(maximum, max(minimum, parsed))


def _vector_literal(values: list[float] | None) -> str | None:
    if not values or len(values) != 384:
        return None
    try:
        components = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not (-1.0e10 < value < 1.0e10) for value in components):
        return None
    return "[" + ",".join(format(value, ".9g") for value in components) + "]"


def _json_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            return decoded if isinstance(decoded, list) else []
        except (TypeError, ValueError):
            return []
    return []


def _safe_capabilities(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    result = []
    for value in values:
        capability = str(value or "").strip()
        if capability and _CAPABILITY_RE.fullmatch(capability) and capability not in result:
            result.append(capability)
        if len(result) >= _MAX_CAPABILITIES:
            break
    return result


def _safe_entity_refs(values: Any) -> list[dict[str, str]]:
    if not isinstance(values, (list, tuple)):
        return []
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for value in values[:_MAX_ENTITY_REFS]:
        if not isinstance(value, dict):
            continue
        capability = str(value.get("capability_id") or "")
        entity_type = str(value.get("entity_type") or "")
        ref_hash = str(value.get("ref_hash") or "")
        if not _CAPABILITY_RE.fullmatch(capability) or not _ENTITY_KEY_RE.fullmatch(entity_type):
            continue
        if not re.fullmatch(r"[a-f0-9]{64}", ref_hash):
            continue
        identity = (capability, entity_type, ref_hash)
        if identity not in seen:
            seen.add(identity)
            result.append({"capability_id": capability, "entity_type": entity_type, "ref_hash": ref_hash})
    return result


def _memory_enabled_sync(tenant_id: str, user_id: str) -> bool:
    if not tenant_id or not user_id or user_id == "_legacy":
        return False
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        row = db.execute(
            select(User.user_id, UserMemorySetting.memory_enabled)
            .select_from(User)
            .outerjoin(UserMemorySetting, (UserMemorySetting.tenant_id == User.tenant_id)
                       & (UserMemorySetting.user_id == User.user_id))
            .where(User.tenant_id == tenant_id, User.user_id == user_id, User.is_active.is_(True))
            .limit(1)
        ).first()
    if row is None:
        return False
    configured = row[1]
    return bool(settings.USER_MEMORY_ENABLED_DEFAULT if configured is None else configured)


def _compact_retention_sync(tenant_id: str, user_id: str) -> int:
    """Delete at most 100 expired episodes for this enabled tenant/user."""
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        result = db.execute(text("""
            WITH expired AS (
                SELECT episode_row_id
                FROM memory_episodes
                WHERE tenant_id = :tenant_id
                  AND user_id = :user_id
                  AND retention_until <= NOW()
                ORDER BY retention_until ASC
                LIMIT :batch_limit
            )
            DELETE FROM memory_episodes AS episode
            USING expired
            WHERE episode.episode_row_id = expired.episode_row_id
              AND episode.tenant_id = :tenant_id
              AND episode.user_id = :user_id
              AND EXISTS (
                  SELECT 1
                  FROM users AS owner
                  LEFT JOIN user_memory_settings AS memory_setting
                    ON memory_setting.tenant_id = owner.tenant_id
                   AND memory_setting.user_id = owner.user_id
                  WHERE owner.tenant_id = :tenant_id
                    AND owner.user_id = :user_id
                    AND owner.is_active IS TRUE
                    AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
              )
            RETURNING episode.episode_row_id
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "batch_limit": _MAX_COMPACTION_ROWS,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
        })
        deleted = len(result.fetchall())
        if deleted:
            db.commit()
        return deleted


def _episode_idempotency_key(tenant_id: str, user_id: str, session_id: str, episode: Any) -> str:
    source = episode.source_reference if isinstance(episode.source_reference, dict) else {}
    identity = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "session_id": session_id,
        "episode_id": str(episode.episode_id),
        "source_id": str(source.get("source_id") or ""),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


async def _passage_embedding(text_value: str, tenant_id: str, user_id: str) -> list[float] | None:
    try:
        timeout = min(3, max(1, int(settings.MEMORY_EMBEDDING_TIMEOUT_SECONDS)))
        vectors = await asyncio.wait_for(
            embed_texts([text_value[:1000]], purpose="passage", tenant_id=tenant_id, user_id=user_id),
            timeout=timeout,
        )
        return vectors[0] if vectors and len(vectors[0]) == 384 else None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("episodic_memory_embedding_fallback error_type=%s", type(exc).__name__)
        return None




def _normalise_occurred_at(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else datetime.now(timezone.utc)
        except (TypeError, ValueError):
            parsed = datetime.now(timezone.utc)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _record_episode_sync(
    tenant_id: str,
    user_id: str,
    session_id: str,
    episode: Any,
    idempotency_key: str,
    embedding: list[float] | None,
    retention_days: int,
) -> str:
    source = episode.source_reference if isinstance(episode.source_reference, dict) else {}
    safe_source = {
        "kind": "working_memory_ledger",
        "session_id": session_id[:64],
        "source_id": str(source.get("source_id") or "")[:64],
    }
    capabilities = _safe_capabilities(episode.capability_ids)
    entity_refs = _safe_entity_refs(episode.entity_refs)
    vector = _vector_literal(embedding)
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        inserted = db.execute(text("""
            INSERT INTO memory_episodes (
                episode_id, tenant_id, user_id, session_id, idempotency_key,
                objective, event_summary, outcome, entity_refs, capability_ids,
                occurred_at, retention_until, source_reference, embedding, created_at
            )
            SELECT
                :episode_id, :tenant_id, :user_id, :session_id, :idempotency_key,
                :objective, :event_summary, :outcome,
                CAST(:entity_refs AS jsonb), CAST(:capability_ids AS jsonb),
                :occurred_at, NOW() + (:retention_days * INTERVAL '1 day'),
                CAST(:source_reference AS jsonb), CAST(:embedding AS vector), NOW()
            FROM users AS owner
            LEFT JOIN user_memory_settings AS memory_setting
              ON memory_setting.tenant_id = owner.tenant_id
             AND memory_setting.user_id = owner.user_id
            WHERE owner.tenant_id = :tenant_id
              AND owner.user_id = :user_id
              AND owner.is_active IS TRUE
              AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
            ON CONFLICT (tenant_id, user_id, idempotency_key) DO NOTHING
            RETURNING episode_id
        """), {
            "episode_id": str(episode.episode_id)[:64],
            "tenant_id": tenant_id,
            "user_id": user_id,
            "session_id": session_id,
            "idempotency_key": idempotency_key,
            "objective": str(episode.objective)[:300],
            "event_summary": str(episode.event_summary)[:500],
            "outcome": str(episode.outcome),
            "entity_refs": json.dumps(entity_refs, separators=(",", ":")),
            "capability_ids": json.dumps(capabilities, separators=(",", ":")),
            "occurred_at": _normalise_occurred_at(episode.occurred_at),
            "retention_days": retention_days,
            "source_reference": json.dumps(safe_source, separators=(",", ":")),
            "embedding": vector,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
        }).scalar_one_or_none()
        if inserted:
            db.commit()
            return str(inserted)
        return ""


async def record_episode(
    tenant_id: str, user_id: str, session_id: str, episode: Any, *, strict: bool = False,
) -> str:
    """Persist one idempotent episode; an unavailable embedding uses lexical retrieval.

    In strict mode, transient storage failures propagate so a durable processing job
    can retry. A blank ID remains a valid no-op (disabled memory, opt-out, unsafe
    content, or an already persisted idempotent episode).
    """
    from package.app.agent.memory_contracts import Episode

    if not settings.MEMORY_EPISODE_WRITE_ENABLED:
        return ""
    if not tenant_id or not user_id or user_id == "_legacy" or not session_id:
        return ""
    if not isinstance(episode, Episode) or episode.outcome not in {"success", "partial", "failed", "unknown"}:
        return ""
    objective = str(episode.objective or "").strip()
    summary = str(episode.event_summary or "").strip()
    if not memory_text_is_safe(objective) or not memory_text_is_safe(summary):
        return ""
    capabilities = _safe_capabilities(episode.capability_ids)
    entity_refs = _safe_entity_refs(episode.entity_refs)
    if not capabilities and not entity_refs:
        return ""
    try:
        if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
            return ""
    except Exception as exc:
        logger.warning("episodic_memory_opt_out_check_failed error_type=%s", type(exc).__name__)
        if strict:
            raise
        return ""
    semantic_text = " ".join([objective, summary, *capabilities])[:1000]
    embedding = await _passage_embedding(semantic_text, tenant_id, user_id)
    retention_days = _bounded_int(
        settings.MEMORY_EPISODE_RETENTION_DAYS, _DEFAULT_RETENTION_DAYS, 1, 3650,
    )
    key = _episode_idempotency_key(tenant_id, user_id, session_id, episode)
    try:
        return await asyncio.to_thread(
            _record_episode_sync, tenant_id, user_id, session_id, episode,
            key, embedding, retention_days,
        )
    except Exception as exc:
        logger.warning("episodic_memory_record_failed error_type=%s", type(exc).__name__)
        if strict:
            raise
        return ""


def _retrieve_episodes_sync(
    tenant_id: str,
    user_id: str,
    query_embedding: list[float] | None,
    query: str,
    capability_ids: list[str],
    entity_refs: list[dict[str, str]],
    window: int,
) -> list[dict[str, Any]]:
    vector = _vector_literal(query_embedding)
    query = str(query or "")[:500]
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        rows = db.execute(text("""
            WITH recent_episodes AS (
                SELECT episode_row_id, episode_id, objective, event_summary, outcome,
                       entity_refs, capability_ids, occurred_at, source_reference, embedding
                FROM memory_episodes
                WHERE tenant_id = :tenant_id
                  AND user_id = :user_id
                  AND retention_until > NOW()
                  AND EXISTS (
                      SELECT 1
                      FROM users AS owner
                      LEFT JOIN user_memory_settings AS memory_setting
                        ON memory_setting.tenant_id = owner.tenant_id
                       AND memory_setting.user_id = owner.user_id
                      WHERE owner.tenant_id = :tenant_id
                        AND owner.user_id = :user_id
                        AND owner.is_active IS TRUE
                        AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                  )
                ORDER BY occurred_at DESC
                LIMIT :window
            )
            SELECT episode_id, objective, event_summary, outcome, entity_refs,
                   capability_ids, occurred_at, source_reference,
                   CASE WHEN embedding IS NULL OR CAST(:q AS vector) IS NULL THEN NULL
                        ELSE 1.0 - (embedding <=> CAST(:q AS vector))
                   END AS cosine_score
            FROM recent_episodes
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "window": window,
            "q": vector,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
        }).mappings().all()

    query_terms = memory_terms(query)
    requested_capabilities = set(_safe_capabilities(capability_ids))
    requested_entities = {
        (str(item.get("capability_id")), str(item.get("entity_type")), str(item.get("ref_hash")))
        for item in _safe_entity_refs(entity_refs)
    }
    ranked: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        caps = _safe_capabilities(_json_list(row.get("capability_ids")))
        refs = _safe_entity_refs(_json_list(row.get("entity_refs")))
        fact_text = f"{row.get('objective') or ''} {row.get('event_summary') or ''} {' '.join(caps)}"
        terms = memory_terms(fact_text)
        lexical = len(query_terms.intersection(terms)) / max(1, len(query_terms)) if query_terms else 0.0
        stored_entities = {
            (item["capability_id"], item["entity_type"], item["ref_hash"])
            for item in refs
        }
        entity_match = bool(requested_entities.intersection(stored_entities))
        capability_match = bool(requested_capabilities.intersection(caps))
        cosine = row.get("cosine_score")
        if cosine is not None:
            try:
                semantic = min(1.0, max(0.0, float(cosine)))
            except (TypeError, ValueError):
                semantic = 0.0
            score = 0.55 * semantic + 0.20 * lexical + 0.15 * float(entity_match) + 0.10 * float(capability_match)
        else:
            score = 0.65 * lexical + 0.20 * float(entity_match) + 0.15 * float(capability_match)
        ranked.append((score, {
            "episode_id": str(row["episode_id"]),
            "objective": str(row["objective"] or ""),
            "event_summary": str(row["event_summary"] or ""),
            "outcome": str(row["outcome"] or "unknown"),
            "entity_refs": refs,
            "capability_ids": caps,
            "occurred_at": row["occurred_at"].isoformat() if row["occurred_at"] else None,
            "source_reference": row.get("source_reference") if isinstance(row.get("source_reference"), dict) else {},
            "relevance_score": score,
        }))
    ranked.sort(key=lambda item: (item[0], str(item[1].get("occurred_at") or ""), item[1]["episode_id"]), reverse=True)
    return [item for _score, item in ranked]


async def retrieve_episodes(
    tenant_id: str,
    user_id: str,
    query: str,
    *,
    capability_ids: list[str] | None = None,
    entity_refs: list[dict[str, Any]] | None = None,
    top_k: int | None = None,
    query_embedding: list[float] | None = None,
) -> list[Any]:
    """Retrieve recent episodes within a hard window, ranked by vector, lexical and refs."""
    from package.app.agent.memory_contracts import Episode

    if not settings.MEMORY_RETRIEVAL_ENABLED or not tenant_id or not user_id or user_id == "_legacy":
        return []
    try:
        if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
            return []
        window = _bounded_int(settings.MEMORY_EPISODE_WINDOW, _DEFAULT_WINDOW, 1, _MAX_WINDOW)
        requested = top_k if top_k is not None else settings.MEMORY_EPISODIC_TOP_K
        try:
            limit = min(_MAX_TOP_K, max(1, int(requested)))
        except (TypeError, ValueError):
            limit = _DEFAULT_TOP_K
        query_text = str(query or "")[:500]
        rows = await asyncio.to_thread(
            _retrieve_episodes_sync, tenant_id, user_id, query_embedding, query_text,
            capability_ids or [], entity_refs or [], window,
        )
        return [Episode(
            episode_id=row["episode_id"],
            objective=row["objective"],
            event_summary=row["event_summary"],
            outcome=row["outcome"],
            entity_refs=row["entity_refs"],
            capability_ids=row["capability_ids"],
            occurred_at=row["occurred_at"],
            source_reference={**row["source_reference"], "retrieval_score": row["relevance_score"]},
        ) for row in rows[:limit] if float(row.get("relevance_score") or 0.0) >= 0.15]
    except Exception as exc:
        logger.warning("episodic_memory_retrieval_failed error_type=%s", type(exc).__name__)
        return []


def _hash_entity_reference(capability_id: str, raw_reference: str) -> dict[str, str] | None:
    value = str(raw_reference or "").strip()
    if ":" not in value:
        return None
    key, entity_id = value.split(":", 1)
    key = key.casefold()
    if not _ENTITY_KEY_RE.fullmatch(key) or not entity_id:
        return None
    digest = hashlib.sha256(entity_id.encode("utf-8")).hexdigest()
    return {"capability_id": capability_id, "entity_type": key, "ref_hash": digest}


def _capability_display_names(capabilities: list[str]) -> list[str]:
    try:
        from package.app.agent.capability_catalog import CapabilityCatalog
        from package.app.plugins.registry import plugin_registry

        catalog = CapabilityCatalog.from_registry(plugin_registry)
    except Exception:
        return []
    names = []
    for capability_id in capabilities:
        capability = catalog.get(capability_id)
        if capability is None:
            continue
        display = f"{capability.plugin} {capability.name}".strip()
        if display and memory_text_is_safe(display[:160]):
            names.append(display[:80])
    return names


def retrieval_hints_from_snapshot(snapshot: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
    """Derive recent capability and hashed-entity hints using the write-time hash function."""
    ledger = snapshot.get("call_ledger") if isinstance(snapshot, dict) else None
    if not isinstance(ledger, list):
        return [], []
    selected_turn_keys: list[str] = []
    for entry in reversed(ledger):
        if not isinstance(entry, dict) or str(entry.get("plugin") or "") == "knowledge_base":
            continue
        turn_key = str(entry.get("turn_key") or "")[:64]
        if turn_key and turn_key not in selected_turn_keys:
            selected_turn_keys.append(turn_key)
        if len(selected_turn_keys) >= 3:
            break
    selected_turns = set(selected_turn_keys)
    if not selected_turns:
        selected_turns = {
            str(turn_id) for turn_id in sorted({
                int(entry.get("turn_id") or 0)
                for entry in ledger
                if isinstance(entry, dict) and str(entry.get("plugin") or "") != "knowledge_base"
                and str(entry.get("turn_id") or "").isdigit()
            }, reverse=True)[:3]
        }
    capabilities: list[str] = []
    entity_refs: list[dict[str, str]] = []
    for entry in ledger:
        if not isinstance(entry, dict) or str(entry.get("plugin") or "") == "knowledge_base":
            continue
        entry_turn_key = str(entry.get("turn_key") or "")[:64]
        if selected_turn_keys:
            if entry_turn_key not in selected_turns:
                continue
        else:
            try:
                entry_turn = str(int(entry.get("turn_id") or 0))
            except (TypeError, ValueError):
                continue
            if entry_turn not in selected_turns:
                continue
        capability = str(entry.get("tool_id") or "")
        if capability and _CAPABILITY_RE.fullmatch(capability) and capability not in capabilities:
            capabilities.append(capability)
        for raw_reference in (entry.get("shown_item_ids") or [])[:20]:
            hashed = _hash_entity_reference(capability, str(raw_reference))
            if hashed:
                entity_refs.append(hashed)
            if len(entity_refs) >= _MAX_ENTITY_REFS:
                break
        if len(capabilities) >= _MAX_CAPABILITIES or len(entity_refs) >= _MAX_ENTITY_REFS:
            break
    return _safe_capabilities(capabilities), _safe_entity_refs(entity_refs)


def _episode_from_snapshot(
    snapshot: dict[str, Any], session_id: str, user_message: str, turn_key: str = "",
) -> Any | None:
    from package.app.agent.memory_contracts import Episode

    requested_turn_key = str(turn_key or "")[:64]
    if not requested_turn_key:
        requested_turn_key = str(snapshot.get("turn_key") or "")[:64]
    try:
        turn_id = int(snapshot.get("turn_id") or 0)
    except (TypeError, ValueError):
        return None
    if not requested_turn_key and turn_id <= 0:
        return None
    ledger = snapshot.get("call_ledger")
    if not isinstance(ledger, list):
        return None
    current_entries = []
    for entry in ledger:
        if not isinstance(entry, dict):
            continue
        if requested_turn_key:
            belongs_to_turn = str(entry.get("turn_key") or "")[:64] == requested_turn_key
        else:
            try:
                entry_turn_id = int(entry.get("turn_id") or 0)
            except (TypeError, ValueError):
                continue
            belongs_to_turn = entry_turn_id == turn_id
        if belongs_to_turn and str(entry.get("plugin") or "") != "knowledge_base":
            current_entries.append(entry)
    outcome_record = (snapshot.get("workflow_outcomes") or {}).get(requested_turn_key, {}) if requested_turn_key else {}
    capabilities = _safe_capabilities([
        entry.get("tool_id") for entry in current_entries if isinstance(entry, dict)
    ])
    if not capabilities and isinstance(outcome_record, dict):
        capabilities = _safe_capabilities(outcome_record.get("capability_ids") or [])
    if not capabilities:
        return None

    call_ids: list[str] = []
    entity_refs: list[dict[str, str]] = []
    for entry in current_entries:
        call_id = str(entry.get("call_id") or "").strip()
        if call_id and call_id not in call_ids:
            call_ids.append(call_id)
        capability = str(entry.get("tool_id") or "")
        for ref in (entry.get("shown_item_ids") or [])[:20]:
            hashed = _hash_entity_reference(capability, str(ref))
            if hashed:
                entity_refs.append(hashed)
            if len(entity_refs) >= _MAX_ENTITY_REFS:
                break
        if len(entity_refs) >= _MAX_ENTITY_REFS:
            break
    entity_refs = _safe_entity_refs(entity_refs)
    turn_identity = requested_turn_key or str(turn_id)
    outcome = str(outcome_record.get("outcome") or "").lower() if isinstance(outcome_record, dict) else ""
    if outcome not in {"success", "partial", "failed", "unknown"}:
        entry_statuses = {str(entry.get("result_status") or "unknown").lower() for entry in current_entries}
        if "partial" in entry_statuses or ("success" in entry_statuses and any(s in {"error", "failed", "timeout", "unknown"} for s in entry_statuses)):
            outcome = "partial"
        elif entry_statuses and entry_statuses.issubset({"success", "ok", "empty"}):
            outcome = "success"
        elif entry_statuses and entry_statuses.issubset({"error", "failed", "timeout", "rate_limited", "rejected"}):
            outcome = "failed"
        else:
            outcome = "unknown"
    source_id = hashlib.sha256(
        (session_id + ":" + turn_identity + ":" + ":".join(call_ids)).encode("utf-8")
    ).hexdigest()
    episode_id = hashlib.sha256(("episode:" + source_id).encode("utf-8")).hexdigest()

    request_text = " ".join(
        "".join(character for character in str(user_message or "") if character.isprintable()).split()
    )
    request_objective = request_text[:160]
    if memory_text_is_safe(request_objective):
        objective = request_objective
    else:
        display_names = _capability_display_names(capabilities)
        if not display_names:
            return None
        objective = ("Completed workflow: " + ", ".join(display_names))[:160]
        if not memory_text_is_safe(objective):
            return None

    raw_updated = next((entry.get("updated_at") for entry in current_entries if entry.get("updated_at")), None)
    try:
        occurred_at = datetime.fromisoformat(str(raw_updated).replace("Z", "+00:00")) if raw_updated else datetime.now(timezone.utc)
        if occurred_at.tzinfo is None:
            occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        occurred_at = datetime.now(timezone.utc)
    return Episode(
        episode_id=episode_id,
        objective=objective,
        event_summary=f"Tool-assisted request outcome: {outcome}.",
        outcome=outcome,
        entity_refs=entity_refs,
        capability_ids=capabilities,
        occurred_at=occurred_at.isoformat(),
        source_reference={
            "kind": "working_memory_ledger",
            "session_id": session_id,
            "source_id": source_id,
            "turn_key": requested_turn_key,
        },
    )


async def consolidate_turn_memory(
    tenant_id: str,
    user_id: str,
    session_id: str,
    turn_reference: dict[str, Any],
    *, strict: bool = False,
) -> bool:
    """Record one completed, tool-backed turn without copying provider results."""
    if not settings.MEMORY_EPISODE_WRITE_ENABLED:
        return True
    if not tenant_id or not user_id or user_id == "_legacy" or not session_id:
        return True
    reference = turn_reference if isinstance(turn_reference, dict) else {}
    if not reference.get("turn_completed") or reference.get("turn_failed"):
        return True
    try:
        if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
            return True
        from package.app.agent.memory import load_memory
        snapshot = await load_memory(session_id, tenant_id, user_id)
        if not snapshot:
            return True
        episode = _episode_from_snapshot(
            snapshot,
            session_id,
            str(reference.get("user_message") or ""),
            str(reference.get("turn_key") or ""),
        )
        if episode is None:
            return True
        await asyncio.to_thread(_compact_retention_sync, tenant_id, user_id)
        await record_episode(tenant_id, user_id, session_id, episode, strict=strict)
        if episode.outcome == "success" and settings.MEMORY_PROCEDURES_ENABLED:
            from package.app.agent.procedural_memory import extract_procedure_candidates
            await extract_procedure_candidates(tenant_id, user_id)
        return True
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("episodic_memory_consolidation_failed error_type=%s", type(exc).__name__)
        if strict:
            raise
        return False
