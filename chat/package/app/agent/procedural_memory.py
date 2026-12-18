"""Candidate extraction and guarded retrieval of reviewed workflow hints."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict
from typing import Any

from sqlalchemy import and_, select, text, bindparam

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.db.models import User, UserMemorySetting
from sharedlib.memory_text import configure_memory_statement_timeout, memory_terms

logger = logging.getLogger(__name__)

_DEFAULT_EPISODE_WINDOW = 500
_MAX_EPISODE_WINDOW = 500
_MAX_CANDIDATES_PER_SCAN = 10
_MAX_SUPPORTING_EPISODES = 10
_MAX_PROCEDURE_ROWS = 50
_MAX_CAPABILITIES = 12
_MAX_TOP_K = 20
_SCAN_INTERVAL_SECONDS = 3600
_SCAN_CACHE_SIZE = 100
_CAPABILITY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_HASH_RE = re.compile(r"^[a-f0-9]{64}$")
_SCAN_CACHE: OrderedDict[tuple[str, str], tuple[float, str, str]] = OrderedDict()


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        parsed = default
    return min(maximum, max(minimum, parsed))


def _safe_capabilities(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    result: list[str] = []
    for item in values:
        value = str(item or "").strip()
        if value and _CAPABILITY_RE.fullmatch(value) and value not in result:
            result.append(value)
        if len(result) >= _MAX_CAPABILITIES:
            break
    return result


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}
    return {}


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except (TypeError, ValueError):
            return []
    return []


def _memory_enabled_sync(tenant_id: str, user_id: str) -> bool:
    if not tenant_id or not user_id or user_id == "_legacy":
        return False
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
    return bool(settings.USER_MEMORY_ENABLED_DEFAULT if row[1] is None else row[1])


def _live_catalog():
    from package.app.agent.capability_catalog import CapabilityCatalog
    from package.app.plugins.registry import plugin_registry

    plugins = list(plugin_registry.all_plugins)
    if not plugins:
        return CapabilityCatalog(), set()
    return CapabilityCatalog.from_registry(plugin_registry), {str(plugin.name) for plugin in plugins}


def _capability_hash(capability: Any) -> str:
    schema = capability.as_dict()
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _catalog_fingerprint(catalog: Any, loaded_plugins: set[str]) -> str:
    capabilities = sorted(
        (item.tool_id, _capability_hash(item)) for item in catalog.all()
    )
    payload = json.dumps(
        {"plugins": sorted(loaded_plugins), "capabilities": capabilities},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _catalog_hashes(
    catalog: Any, capability_ids: list[str], loaded_plugins: set[str],
) -> dict[str, str] | None:
    if not catalog.all() or not loaded_plugins:
        return None
    hashes: dict[str, str] = {}
    for capability_id in capability_ids:
        plugin_name = capability_id.split(".", 1)[0]
        if plugin_name not in loaded_plugins:
            return None
        capability = catalog.get(capability_id)
        if capability is None:
            return None
        hashes[capability_id] = _capability_hash(capability)
    return hashes


def _validate_live_capabilities(
    catalog: Any,
    loaded_plugins: set[str],
    required: list[str],
    saved_hashes: dict[str, Any],
) -> str:
    """Return valid, invalid, or skip; an unloaded plugin is never deprecated."""
    if not loaded_plugins or not catalog.all() or not required:
        return "skip"
    required_plugins = {capability_id.split(".", 1)[0] for capability_id in required}
    if not required_plugins.issubset(loaded_plugins):
        return "skip"
    if set(saved_hashes) != set(required):
        return "skip"
    for capability_id in required:
        capability = catalog.get(capability_id)
        if capability is None:
            return "invalid"
        saved_hash = saved_hashes.get(capability_id)
        if not isinstance(saved_hash, str) or not _HASH_RE.fullmatch(saved_hash):
            return "skip"
        if saved_hash != _capability_hash(capability):
            return "invalid"
    return "valid"


def _episode_paths_sync(tenant_id: str, user_id: str, window: int) -> list[dict[str, Any]]:
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        rows = db.execute(text("""
            SELECT episode_id, capability_ids, occurred_at
            FROM memory_episodes
            WHERE tenant_id = :tenant_id
              AND user_id = :user_id
              AND outcome = 'success'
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
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "window": window,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
        }).mappings().all()
    return [dict(row) for row in rows]


def _latest_episode_id_sync(tenant_id: str, user_id: str) -> str:
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        value = db.execute(text("""
            SELECT episode.episode_id
            FROM memory_episodes AS episode
            WHERE episode.tenant_id = :tenant_id AND episode.user_id = :user_id
              AND episode.retention_until > NOW()
              AND EXISTS (
                  SELECT 1 FROM users AS owner
                  LEFT JOIN user_memory_settings AS memory_setting
                    ON memory_setting.tenant_id = owner.tenant_id
                   AND memory_setting.user_id = owner.user_id
                  WHERE owner.tenant_id = :tenant_id
                    AND owner.user_id = :user_id
                    AND owner.is_active IS TRUE
                    AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
              )
            ORDER BY episode.occurred_at DESC, episode.episode_id DESC
            LIMIT 1
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
        }).scalar_one_or_none()
    return str(value or "")


def _scan_due(
    tenant_id: str, user_id: str, latest_episode_id: str, plugin_fingerprint: str, *, force: bool,
) -> bool:
    key = (tenant_id, user_id)
    now = time.monotonic()
    last = _SCAN_CACHE.get(key)
    if (
        not force and last is not None
        and last[1] == latest_episode_id
        and last[2] == plugin_fingerprint
        and now - last[0] < _SCAN_INTERVAL_SECONDS
    ):
        _SCAN_CACHE.move_to_end(key)
        return False
    _SCAN_CACHE[key] = (now, latest_episode_id, plugin_fingerprint)
    _SCAN_CACHE.move_to_end(key)
    while len(_SCAN_CACHE) > _SCAN_CACHE_SIZE:
        _SCAN_CACHE.popitem(last=False)
    return True


def _candidate_groups(rows: list[dict[str, Any]]) -> list[tuple[tuple[str, ...], list[str]]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for row in rows:
        raw_path = _json_list(row.get("capability_ids"))
        if (
            not raw_path
            or len(raw_path) > _MAX_CAPABILITIES
            or any(not isinstance(value, str) or not _CAPABILITY_RE.fullmatch(value) for value in raw_path)
            or len(set(raw_path)) != len(raw_path)
        ):
            continue
        path = tuple(raw_path)
        episode_id = str(row.get("episode_id") or "").strip()[:64]
        if not episode_id:
            continue
        bucket = groups.setdefault(path, [])
        if episode_id not in bucket and len(bucket) < _MAX_SUPPORTING_EPISODES:
            bucket.append(episode_id)
    candidates = [
        (path, episode_ids) for path, episode_ids in groups.items()
        if len(episode_ids) >= 2
    ]
    candidates.sort(key=lambda item: (len(item[1]), len(item[0])), reverse=True)
    return candidates[:_MAX_CANDIDATES_PER_SCAN]


def _candidate_description(path: tuple[str, ...], catalog: Any) -> tuple[str, str, list[dict[str, Any]]]:
    names = []
    steps = []
    for index, capability_id in enumerate(path, start=1):
        capability = catalog.get(capability_id)
        if capability is None:
            return "", "", []
        display = f"{capability.plugin}: {capability.name}"
        names.append(display[:100])
        steps.append({"order": index, "capability_id": capability_id})
    name = "Workflow: " + " then ".join(names)
    trigger = "When a request requires this capability sequence: " + " then ".join(names)
    return name[:200], trigger[:500], steps


def _upsert_candidates_sync(
    tenant_id: str,
    user_id: str,
    candidates: list[dict[str, Any]],
) -> int:
    if not candidates:
        return 0
    skill_ids = [str(item["skill_id"]) for item in candidates]
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        existing_rows = db.execute(text("""
            SELECT requested.skill_id,
                   latest.version AS latest_version,
                   live.version AS live_version,
                   live.status AS live_status,
                   live.capability_schema_hashes AS live_capability_schema_hashes
            FROM unnest(CAST(:skill_ids AS varchar[])) AS requested(skill_id)
            LEFT JOIN LATERAL (
                SELECT memory_proc.version
                FROM memory_procedures AS memory_proc
                WHERE memory_proc.tenant_id = :tenant_id
                  AND memory_proc.user_id = :user_id
                  AND memory_proc.skill_id = requested.skill_id
                ORDER BY memory_proc.version DESC
                LIMIT 1
            ) AS latest ON TRUE
            LEFT JOIN LATERAL (
                SELECT memory_proc.version, memory_proc.status, memory_proc.capability_schema_hashes
                FROM memory_procedures AS memory_proc
                WHERE memory_proc.tenant_id = :tenant_id
                  AND memory_proc.user_id = :user_id
                  AND memory_proc.skill_id = requested.skill_id
                  AND memory_proc.status IN ('candidate', 'active')
                ORDER BY memory_proc.version DESC
                LIMIT 1
            ) AS live ON TRUE
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "skill_ids": skill_ids,
        }).mappings().all()
        existing_by_skill: dict[str, list[dict[str, Any]]] = {}
        for row in existing_rows:
            existing_by_skill[str(row["skill_id"])] = [dict(row)]

        supporting_updates: list[dict[str, Any]] = []
        deprecated_skill_ids: list[str] = []
        inserts: list[dict[str, Any]] = []
        for item in candidates:
            skill_id = str(item["skill_id"])
            versions = existing_by_skill.get(skill_id, [])
            current_hashes = item["capability_schema_hashes"]
            live_versions = [row for row in versions if row.get("live_version") is not None]
            same_live = next((
                row for row in live_versions
                if _json_object(row.get("live_capability_schema_hashes")) == current_hashes
            ), None)
            if same_live is not None:
                if same_live.get("live_status") == "candidate":
                    supporting_updates.append({
                        "skill_id": skill_id,
                        "version": int(same_live["live_version"]),
                        "supporting_episode_ids": item["supporting_episode_ids"],
                    })
                continue

            if live_versions:
                previous_hashes = _json_object(live_versions[0].get("live_capability_schema_hashes"))
                required_ids = item["required_capabilities"]
                if (
                    set(previous_hashes) != set(required_ids)
                    or any(not isinstance(previous_hashes.get(capability_id), str)
                           or not _HASH_RE.fullmatch(previous_hashes[capability_id])
                           for capability_id in required_ids)
                ):
                    continue
                deprecated_skill_ids.append(skill_id)
            latest_version = int(versions[0].get("latest_version") or 0) if versions else 0
            next_version = latest_version + 1
            inserts.append({
                "skill_id": skill_id,
                "version": next_version,
                "name": item["name"],
                "trigger_description": item["trigger_description"],
                "preconditions": {},
                "steps": item["steps"],
                "required_capabilities": item["required_capabilities"],
                "capability_schema_hashes": item["capability_schema_hashes"],
                "supporting_episode_ids": item["supporting_episode_ids"],
            })

        changed = 0
        if supporting_updates:
            result = db.execute(text("""
                UPDATE memory_procedures AS memory_proc
                SET supporting_episode_ids = candidate.supporting_episode_ids,
                    updated_at = NOW()
                FROM jsonb_to_recordset(CAST(:updates AS jsonb)) AS candidate(
                    skill_id varchar, version integer, supporting_episode_ids jsonb
                )
                WHERE memory_proc.tenant_id = :tenant_id
                  AND memory_proc.user_id = :user_id
                  AND memory_proc.skill_id = candidate.skill_id
                  AND memory_proc.version = candidate.version
                  AND memory_proc.status = 'candidate'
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
                "tenant_id": tenant_id,
                "user_id": user_id,
                "updates": json.dumps(supporting_updates, separators=(",", ":")),
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            })
            changed += max(0, int(result.rowcount or 0))

        if deprecated_skill_ids:
            result = db.execute(text("""
                UPDATE memory_procedures
                SET status = 'deprecated', updated_at = NOW()
                WHERE tenant_id = :tenant_id AND user_id = :user_id
                  AND skill_id = ANY(CAST(:skill_ids AS varchar[]))
                  AND status IN ('candidate', 'active')
                  AND EXISTS (
                      SELECT 1 FROM users AS owner
                      LEFT JOIN user_memory_settings AS memory_setting
                        ON memory_setting.tenant_id = owner.tenant_id
                       AND memory_setting.user_id = owner.user_id
                      WHERE owner.tenant_id = :tenant_id
                        AND owner.user_id = :user_id
                        AND owner.is_active IS TRUE
                        AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                  )
            """), {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "skill_ids": deprecated_skill_ids,
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            })
            changed += max(0, int(result.rowcount or 0))

        if inserts:
            result = db.execute(text("""
                INSERT INTO memory_procedures (
                    skill_id, tenant_id, user_id, name, trigger_description,
                    preconditions, steps, required_capabilities, capability_schema_hashes,
                    approval_policy, version, status, supporting_episode_ids,
                    created_at, updated_at
                )
                SELECT
                    candidate.skill_id, :tenant_id, :user_id, candidate.name,
                    candidate.trigger_description, candidate.preconditions, candidate.steps,
                    candidate.required_capabilities, candidate.capability_schema_hashes,
                    'existing_tool_confirmation_policy', candidate.version, 'candidate',
                    candidate.supporting_episode_ids, NOW(), NOW()
                FROM jsonb_to_recordset(CAST(:inserts AS jsonb)) AS candidate(
                    skill_id varchar, version integer, name varchar, trigger_description varchar,
                    preconditions jsonb, steps jsonb, required_capabilities jsonb,
                    capability_schema_hashes jsonb, supporting_episode_ids jsonb
                )
                WHERE EXISTS (
                    SELECT 1 FROM users AS owner
                    LEFT JOIN user_memory_settings AS memory_setting
                      ON memory_setting.tenant_id = owner.tenant_id
                     AND memory_setting.user_id = owner.user_id
                    WHERE owner.tenant_id = :tenant_id
                      AND owner.user_id = :user_id
                      AND owner.is_active IS TRUE
                      AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
                )
                ON CONFLICT (tenant_id, user_id, skill_id, version) DO NOTHING
            """), {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "inserts": json.dumps(inserts, separators=(",", ":")),
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            })
            changed += max(0, int(result.rowcount or 0))

        if changed:
            db.commit()
        return changed


async def extract_procedure_candidates(
    tenant_id: str,
    user_id: str,
    *,
    force: bool = False,
) -> int:
    """Create candidate hints only after two successful episodes share a path."""
    if not settings.MEMORY_PROCEDURES_ENABLED:
        return 0
    if not tenant_id or not user_id or user_id == "_legacy":
        return 0
    try:
        if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
            return 0
        latest_episode_id = await asyncio.to_thread(_latest_episode_id_sync, tenant_id, user_id)
        if not latest_episode_id:
            return 0
        catalog, loaded_plugins = _live_catalog()
        cache_key = (tenant_id, user_id)
        if not loaded_plugins or not catalog.all():
            _SCAN_CACHE.pop(cache_key, None)
            return 0
        catalog_fingerprint = _catalog_fingerprint(catalog, loaded_plugins)
        if not _scan_due(
            tenant_id, user_id, latest_episode_id, catalog_fingerprint, force=force,
        ):
            return 0
        window = _bounded_int(settings.MEMORY_EPISODE_WINDOW, _DEFAULT_EPISODE_WINDOW, 1, _MAX_EPISODE_WINDOW)
        rows = await asyncio.to_thread(_episode_paths_sync, tenant_id, user_id, window)
        groups = _candidate_groups(rows)
        if not groups:
            return 0
        candidates = []
        for path, episode_ids in groups:
            schema_hashes = _catalog_hashes(catalog, list(path), loaded_plugins)
            if schema_hashes is None:
                continue
            skill_id = "proc_" + hashlib.sha256("\x1f".join(path).encode("utf-8")).hexdigest()[:48]
            name, trigger, steps = _candidate_description(path, catalog)
            if not name or not trigger:
                continue
            candidates.append({
                "skill_id": skill_id,
                "name": name,
                "trigger_description": trigger,
                "steps": steps,
                "required_capabilities": list(path),
                "capability_schema_hashes": schema_hashes,
                "supporting_episode_ids": episode_ids,
            })
        return await asyncio.to_thread(_upsert_candidates_sync, tenant_id, user_id, candidates)
    except Exception as exc:
        _SCAN_CACHE.pop((tenant_id, user_id), None)
        logger.warning("procedural_candidate_extraction_failed error_type=%s", type(exc).__name__)
        return 0


def _deprecate_invalid_sync(tenant_id: str, user_id: str, skill_ids: list[str]) -> None:
    if not skill_ids:
        return
    try:
        statement = text("""
            UPDATE memory_procedures
            SET status = 'deprecated', updated_at = NOW()
            WHERE tenant_id = :tenant_id AND user_id = :user_id
              AND skill_id IN :skill_ids
              AND status IN ('candidate', 'active')
              AND EXISTS (
                  SELECT 1 FROM users AS owner
                  LEFT JOIN user_memory_settings AS memory_setting
                    ON memory_setting.tenant_id = owner.tenant_id
                   AND memory_setting.user_id = owner.user_id
                  WHERE owner.tenant_id = :tenant_id
                    AND owner.user_id = :user_id
                    AND owner.is_active IS TRUE
                    AND COALESCE(memory_setting.memory_enabled, :memory_enabled_default) IS TRUE
              )
        """).bindparams(bindparam("skill_ids", expanding=True))
        with get_sync_session() as db:
            configure_memory_statement_timeout(db)
            result = db.execute(statement, {
                "tenant_id": tenant_id,
                "user_id": user_id,
                "skill_ids": skill_ids[:_MAX_PROCEDURE_ROWS],
                "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            })
            if int(result.rowcount or 0) > 0:
                db.commit()
    except Exception as exc:
        logger.warning("procedural_deprecation_failed error_type=%s", type(exc).__name__)


def _active_rows_sync(tenant_id: str, user_id: str) -> list[dict[str, Any]]:
    with get_sync_session() as db:
        configure_memory_statement_timeout(db)
        rows = db.execute(text("""
            SELECT skill_id, name, trigger_description, preconditions, steps,
                   required_capabilities, capability_schema_hashes, approval_policy,
                   version, status, supporting_episode_ids
            FROM memory_procedures
            WHERE tenant_id = :tenant_id AND user_id = :user_id
              AND status IN ('candidate', 'active')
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
            ORDER BY updated_at DESC
            LIMIT :row_limit
        """), {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "memory_enabled_default": bool(settings.USER_MEMORY_ENABLED_DEFAULT),
            "row_limit": _MAX_PROCEDURE_ROWS,
        }).mappings().all()
    return [dict(row) for row in rows]


def _ranked_procedures(
    rows: list[dict[str, Any]],
    catalog: Any,
    loaded_plugins: set[str],
    query: str,
    capability_ids: list[str],
    limit: int,
) -> tuple[list[Any], list[str]]:
    from package.app.agent.memory_contracts import Procedure

    query_terms = memory_terms(query)
    requested_capabilities = set(_safe_capabilities(capability_ids))
    ranked: list[tuple[float, Any]] = []
    invalid_skill_ids: list[str] = []
    for row in rows:
        skill_id = str(row.get("skill_id") or "")
        required = _safe_capabilities(_json_list(row.get("required_capabilities")))
        saved_hashes = _json_object(row.get("capability_schema_hashes"))
        validation = _validate_live_capabilities(catalog, loaded_plugins, required, saved_hashes)
        if validation == "invalid":
            if skill_id:
                invalid_skill_ids.append(skill_id)
            continue
        if validation == "skip" or not skill_id:
            continue

        if str(row.get("status") or "") != "active":
            continue
        trigger = str(row.get("trigger_description") or "")
        name = str(row.get("name") or "")
        trigger_terms = memory_terms(name + " " + trigger)
        lexical = len(query_terms.intersection(trigger_terms)) / max(1, len(query_terms)) if query_terms else 0.0
        capability_match = len(requested_capabilities.intersection(required)) / max(1, len(required))
        if lexical <= 0.0 and capability_match <= 0.0:
            continue
        score = 0.75 * lexical + 0.25 * capability_match
        if score < 0.15:
            continue
        procedure = Procedure(
            skill_id=skill_id,
            name=name[:200],
            trigger_description=trigger[:500],
            preconditions=_json_object(row.get("preconditions")),
            steps=_json_list(row.get("steps")),
            required_capabilities=required,
            approval_policy=str(row.get("approval_policy") or "existing_tool_confirmation_policy")[:80],
            version=int(row.get("version") or 1),
            status="active",
            supporting_episode_ids=[str(value)[:64] for value in _json_list(row.get("supporting_episode_ids"))[:10]],
        )
        ranked.append((score, procedure))
    ranked.sort(key=lambda item: (item[0], item[1].skill_id, item[1].version), reverse=True)
    return [item for _score, item in ranked[:limit]], invalid_skill_ids


async def retrieve_procedures(
    tenant_id: str,
    user_id: str,
    query: str,
    *,
    capability_ids: list[str],
    limit: int,
) -> list[Any]:
    """Return only active, current-schema procedures as untrusted hints."""
    if not settings.MEMORY_RETRIEVAL_ENABLED or not settings.MEMORY_PROCEDURES_ENABLED:
        return []
    if not tenant_id or not user_id or user_id == "_legacy":
        return []
    try:
        if not await asyncio.to_thread(_memory_enabled_sync, tenant_id, user_id):
            return []
        if not settings.MEMORY_PROCEDURES_ENABLED:
            return []
        await extract_procedure_candidates(tenant_id, user_id)
        catalog, loaded_plugins = _live_catalog()
        if not loaded_plugins or not catalog.all():
            return []
        rows = await asyncio.to_thread(_active_rows_sync, tenant_id, user_id)
        try:
            top_k = min(_MAX_TOP_K, max(1, int(limit)))
        except (TypeError, ValueError, OverflowError):
            top_k = 2
        procedures, invalid_skill_ids = _ranked_procedures(
            rows, catalog, loaded_plugins, str(query or "")[:500], capability_ids or [], top_k,
        )
        if invalid_skill_ids:
            await asyncio.to_thread(_deprecate_invalid_sync, tenant_id, user_id, invalid_skill_ids)
        return procedures
    except Exception as exc:
        logger.warning("procedural_memory_retrieval_failed error_type=%s", type(exc).__name__)
        return []
