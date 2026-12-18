"""Versioned Redis-backed agent memory with compare-and-set operations."""
from __future__ import annotations
import json
import logging
import time
import asyncio
import re
from html import unescape
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from package.app.settings import settings
from sqlalchemy import select
from package.app.db import get_sync_session
from sharedlib.db.models import ChatSession, ConversationSummary
from package.app.plugins.lua_scripts import get_lua_manager
from package.app.agent.pagination_key import pagination_item_key
from sharedlib.tenant_scope import normalize_tenant_id

logger = logging.getLogger(__name__)

# TTL defaults
MEMORY_TTL = settings.MEMORY_TTL  # seconds; configurable via MEMORY_TTL (default 7 days)

# Maximum number of shown item IDs retained per ledger entry (bounded memory).
_LEDGER_MAX_SHOWN_IDS = getattr(settings, "LEDGER_MAX_SHOWN_IDS", 500)
# Maximum ledger entries kept (one per tool call; oldest dropped first).
_LEDGER_MAX_ENTRIES = getattr(settings, "LEDGER_MAX_ENTRIES", 20)
# Maximum item previews stored per provider page.
_LEDGER_MAX_PAGE_ITEMS = max(5, int(getattr(settings, "LEDGER_MAX_PAGE_ITEMS", 30)))

# ------------------------------------------------------------------ #
# Per-category argument sanitization.                                 #
# READ tools keep typed filters and query text.                       #
# WRITE/DESTRUCTIVE tools keep registered safe references only.       #
# Opaque continuation values are excluded by schema metadata.        #
# ------------------------------------------------------------------ #
_WRITE_STRIP = {
    "body", "text", "message", "description", "content",
    "html_body", "plain_body", "draft_body", "comment", "markdown",
}


def _sanitize_args(raw_args: dict, category: str, capability: Any = None) -> dict:
    """Retain safe continuation context from the registered argument schema.

    Read arguments keep their typed filters and query text, except opaque cursors
    and write bodies. For mutations, only fields explicitly annotated as entity,
    identifier, or memory-retain values are persisted. Provider/tool-name lists
    are deliberately not maintained here.
    """
    cat = str(category or "").upper()
    parameters = getattr(capability, "parameters", {}) or {}
    entity_params = set((getattr(capability, "entity_params", {}) or {}).keys())
    sensitive_params = set(getattr(capability, "sensitive_params", ()) or ())
    result: dict[str, Any] = {}
    for name, value in (raw_args or {}).items():
        schema = parameters.get(name, {}) if isinstance(parameters, dict) else {}
        schema = schema if isinstance(schema, dict) else {}
        if schema.get("x-pagination-token") is True or schema.get("x-pagination-state") is True:
            continue
        is_identifier = bool(
            schema.get("x-memory-retain") is True
            or schema.get("x-identifier") is True
            or schema.get("x-entity-type")
            or name in entity_params
            or (name.endswith(("_id", "_ids", "_key")) and name in sensitive_params)
        )
        if cat in {"WRITE", "DESTRUCTIVE", "MUTATION"}:
            if is_identifier:
                result[name] = value
        elif name not in _WRITE_STRIP:
            result[name] = value
    return result


@dataclass
class SessionState:
    """Versioned session state with CAS support."""
    version: int = 1
    data: dict = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps({
            "version": self.version,
            "data": self.data,
            "updated_at": self.updated_at,
        })

    @classmethod
    def from_json(cls, json_str: str) -> "SessionState":
        obj = json.loads(json_str)
        return cls(
            version=obj.get("version", 1),
            data=obj.get("data", {}),
            updated_at=obj.get("updated_at", time.time()),
        )


def _load_memory_snapshot_sync(session_id: str, tenant_id: str, user_id: str) -> dict:
    if not (session_id and tenant_id and user_id and user_id != "_legacy"):
        return {}
    try:
        with get_sync_session() as db:
            row = db.execute(
                select(ConversationSummary.memory_snapshot)
                .join(ChatSession, ChatSession.session_id == ConversationSummary.session_id)
                .where(
                    ConversationSummary.session_id == session_id,
                    ConversationSummary.tenant_id == tenant_id,
                    ConversationSummary.user_id == user_id,
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.user_id == user_id,
                )
            ).scalar_one_or_none()
        return dict(row or {}) if isinstance(row, dict) else {}
    except Exception as exc:
        logger.warning("agent_memory_snapshot_load_failed error_type=%s", type(exc).__name__)
        return {}


def _save_memory_snapshot_sync(session_id: str, tenant_id: str, user_id: str, snapshot: dict) -> None:
    if not (session_id and tenant_id and user_id and user_id != "_legacy"):
        return
    from datetime import datetime, timezone
    with get_sync_session() as db:
        owned_session = db.execute(select(ChatSession.session_id).where(
            ChatSession.session_id == session_id, ChatSession.tenant_id == tenant_id,
            ChatSession.user_id == user_id,
        ).with_for_update()).scalar_one_or_none()
        if not owned_session:
            return
        row = db.execute(
            select(ConversationSummary).where(
                ConversationSummary.session_id == session_id,
                ConversationSummary.tenant_id == tenant_id,
                ConversationSummary.user_id == user_id,
            )
        ).scalars().first()
        now = datetime.now(timezone.utc)
        if row is None:
            merged_snapshot = dict(snapshot or {})
            row = ConversationSummary(
                session_id=session_id, tenant_id=tenant_id, user_id=user_id,
                summary={}, covers_through=None, memory_snapshot=merged_snapshot, updated_at=now,
            )
        else:
            # The ChatSession row is locked above, serializing snapshot writers for
            # this session. Merge instead of replacing so a delayed older turn cannot
            # erase newer references/ledger entries when Redis is unavailable.
            current_snapshot = row.memory_snapshot if isinstance(row.memory_snapshot, dict) else {}
            row.memory_snapshot = _merge_memory_snapshots(current_snapshot, snapshot or {})
            row.updated_at = now
        db.add(row)
        db.commit()


def _snapshot_timestamp(value: dict[str, Any]) -> float:
    # Prefer request-start time over persistence time. A slow older turn can
    # finish after a newer request; its later save timestamp must not overwrite
    # the newer turn's scalar session context.
    raw = value.get("turn_started_at") if isinstance(value, dict) else None
    if isinstance(raw, (int, float)):
        return float(raw)
    raw = value.get("updated_at") if isinstance(value, dict) else None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _merge_memory_snapshots(latest: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Merge a concurrent turn without replacing newer session state with stale fields.

    The newest scalar/session state wins. The append-oriented tool ledger is merged
    by call ID so independently completed provider reads are not lost.
    """
    latest = dict(latest or {})
    candidate = dict(candidate or {})
    candidate_is_newer = _snapshot_timestamp(candidate) >= _snapshot_timestamp(latest)
    try:
        latest_turn_id = int(latest.get("turn_id") or 0)
    except (TypeError, ValueError):
        latest_turn_id = 0
    try:
        candidate_turn_id = int(candidate.get("turn_id") or 0)
    except (TypeError, ValueError):
        candidate_turn_id = 0
    latest_turn_key = str(latest.get("turn_key") or "")
    candidate_turn_key = str(candidate.get("turn_key") or "")
    latest_ledger = [dict(item) for item in latest.get("call_ledger") or [] if isinstance(item, dict)]
    candidate_ledger = [dict(item) for item in candidate.get("call_ledger") or [] if isinstance(item, dict)]
    if (
        candidate_turn_key and latest_turn_key and candidate_turn_key != latest_turn_key
        and candidate_turn_id <= latest_turn_id
    ):
        replacement_turn_id = latest_turn_id + 1
        for entry in latest_ledger:
            if str(entry.get("turn_key") or "") == candidate_turn_key:
                entry["turn_id"] = replacement_turn_id
        for entry in candidate_ledger:
            if str(entry.get("turn_key") or "") == candidate_turn_key:
                entry["turn_id"] = replacement_turn_id
        candidate["turn_id"] = replacement_turn_id
        pending = candidate.get("pending")
        try:
            pending_turn_id = int(pending.get("created_turn") or 0) if isinstance(pending, dict) else 0
        except (TypeError, ValueError):
            pending_turn_id = 0
        if isinstance(pending, dict) and pending_turn_id == candidate_turn_id:
            pending = dict(pending)
            pending["created_turn"] = replacement_turn_id
            candidate["pending"] = pending
        candidate_turn_id = replacement_turn_id

    merged = dict(latest)
    if candidate_is_newer:
        merged.update(candidate)

    ledger: list[dict[str, Any]] = list(latest_ledger)
    positions = {str(item.get("call_id") or ""): index for index, item in enumerate(ledger) if item.get("call_id")}
    for item in candidate_ledger:
        call_id = str(item.get("call_id") or "")
        if not call_id or call_id not in positions:
            ledger.append(item)
            if call_id:
                positions[call_id] = len(ledger) - 1
            continue
        index = positions[call_id]
        existing = ledger[index]
        preferred = item if candidate_is_newer else existing
        secondary = existing if candidate_is_newer else item
        combined = {**secondary, **preferred}
        shown_ids = list(dict.fromkeys(
            [str(value) for value in existing.get("shown_item_ids") or []]
            + [str(value) for value in item.get("shown_item_ids") or []]
        ))
        if shown_ids:
            combined["shown_item_ids"] = shown_ids[-_LEDGER_MAX_SHOWN_IDS:]
        page_items: list[dict[str, Any]] = []
        page_keys: set[str] = set()
        for page_item in [*(existing.get("page_items") or []), *(item.get("page_items") or [])]:
            if not isinstance(page_item, dict):
                continue
            key = pagination_item_key(page_item)
            if key not in page_keys:
                page_keys.add(key)
                page_items.append(page_item)
        if page_items:
            combined["page_items"] = page_items[-_LEDGER_MAX_PAGE_ITEMS:]
        combined["shown_so_far"] = max(
            int(existing.get("shown_so_far") or 0), int(item.get("shown_so_far") or 0),
        )
        combined["pages_fetched"] = max(
            int(existing.get("pages_fetched") or 0), int(item.get("pages_fetched") or 0),
        )
        ledger[index] = combined
    ledger = ledger[-_LEDGER_MAX_ENTRIES:]
    for entry in ledger:
        if "page_items" in entry and (entry.get("page_items") or not entry.get("all_page_items")):
            entry.pop("all_page_items", None)
    merged["call_ledger"] = ledger

    # Per-turn workflow outcomes are append-oriented just like the call ledger.
    # Merge them independently so concurrent turns cannot erase each other's
    # result classification. Keep only a small recent window for Redis/JSON size.
    outcome_rows: dict[str, Any] = {}
    for source in (latest.get("workflow_outcomes"), candidate.get("workflow_outcomes")):
        if isinstance(source, dict):
            for key, value in source.items():
                if key and isinstance(value, dict):
                    outcome_rows[str(key)[:64]] = dict(value)
    if len(outcome_rows) > 20:
        outcome_rows = dict(list(outcome_rows.items())[-20:])
    if outcome_rows:
        merged["workflow_outcomes"] = outcome_rows

    # Preserve per-source entries from concurrent calls; the newest snapshot wins
    # only for a key it actually updated.
    source_latest = dict(latest.get("per_source_last") or {})
    source_candidate = dict(candidate.get("per_source_last") or {})
    source_merged = dict(source_latest)
    for key, value in source_candidate.items():
        if key not in source_merged or candidate_is_newer:
            source_merged[key] = value
    if source_merged:
        merged["per_source_last"] = source_merged

    merged["turn_id"] = max(latest_turn_id, candidate_turn_id)
    if not candidate_is_newer and latest.get("pending") is not None:
        merged["pending"] = latest["pending"]
    timestamps = [_snapshot_timestamp(latest), _snapshot_timestamp(candidate)]
    newest_ts = max(timestamps)
    if newest_ts:
        merged["updated_at"] = datetime.fromtimestamp(newest_ts, timezone.utc).isoformat()
    return merged


async def _load_memory_versioned(
    session_id: str, tenant_id: str = "default", user_id: str = "_legacy",
) -> tuple[dict, int]:
    """Load memory and the Redis version that protects that exact snapshot."""
    if not session_id:
        return {}, 0
    tenant_id = normalize_tenant_id(tenant_id, settings.DEFAULT_TENANT_ID)
    lua = None
    current_version = 0
    try:
        lua = await get_lua_manager()
        current_version, value = await lua.session_get(session_id, tenant_id, user_id)
        if value:
            state = SessionState.from_json(value)
            return state.data, int(current_version or state.version or 0)
    except Exception as exc:
        logger.warning("agent_memory_redis_load_failed session=%s error_type=%s", session_id, type(exc).__name__)
    try:
        snapshot = await asyncio.to_thread(_load_memory_snapshot_sync, session_id, tenant_id, user_id)
        if snapshot and lua is not None:
            try:
                new_version = int(current_version or 0) + 1
                success, actual_version, current_value = await lua.session_cas(
                    session_id, tenant_id, expected_version=int(current_version or 0),
                    new_value=SessionState(version=new_version, data=snapshot).to_json(),
                    new_version=new_version, ttl=MEMORY_TTL, user_id=user_id,
                )
                if success:
                    return snapshot, new_version
                if current_value:
                    latest = SessionState.from_json(current_value)
                    return latest.data, int(actual_version or latest.version or 0)
                latest_version, latest_value = await lua.session_get(session_id, tenant_id, user_id)
                if latest_value:
                    latest = SessionState.from_json(latest_value)
                    return latest.data, int(latest_version or latest.version or 0)
                return snapshot, int(actual_version or current_version or 0)
            except Exception as exc:
                logger.debug("agent_memory_rehydrate_failed error_type=%s", type(exc).__name__)
        return snapshot, int(current_version or 0)
    except Exception as exc:
        logger.warning("agent_memory_load_failed session=%s error_type=%s", session_id, type(exc).__name__)
        return {}, int(current_version or 0)


async def load_memory(session_id: str, tenant_id: str = "default", user_id: str = "_legacy") -> dict:
    """Load Redis state, rehydrating it from the durable scoped Postgres snapshot on a miss."""
    memory, _version = await _load_memory_versioned(session_id, tenant_id, user_id)
    return memory


_PREVIEW_FIELDS = ("snippet", "preview", "body", "content", "plain_body", "description", "text", "summary", "message")
_TRUNCATE_FIELDS = {"snippet", "preview", "body", "content", "plain_body", "html_body", "description", "text", "summary", "message"}


def _bounded_preview(item: dict) -> str:
    for key in _PREVIEW_FIELDS:
        value = item.get(key)
        if isinstance(value, dict):
            value = value.get("text") or value.get("content") or value.get("value")
        if isinstance(value, list):
            value = " ".join(str(part) for part in value[:4])
        text = str(value or "").strip()
        if text:
            text = unescape(re.sub(r"<[^>]+>", " ", text))
            text = " ".join(text.split())
            return text[:320]
    return ""


def _ledger_page_item(item: Any, position: int) -> dict:
    source = item if isinstance(item, dict) else {"value": item}
    preview = _bounded_preview(source)
    bounded: dict[str, Any] = {"pos": position}
    for key, value in source.items():
        if key == "pos":
            continue
        if key in _TRUNCATE_FIELDS and isinstance(value, str):
            bounded[key] = value[:320]
        elif isinstance(value, (str, int, float, bool)) or value is None:
            bounded[key] = value if not isinstance(value, str) else value[:500]
        elif isinstance(value, list):
            bounded[key] = value[:8]
        elif isinstance(value, dict):
            bounded[key] = {str(k): str(v)[:120] for k, v in list(value.items())[:8]}
    if preview:
        bounded["preview"] = preview
    return bounded


def _ledger_items(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return entry.get("page_items") or entry.get("all_page_items") or []


def _compact_item_references(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    references: list[dict[str, Any]] = []
    for index, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        try:
            position = int(item.get("pos") or index + 1)
        except (TypeError, ValueError):
            position = index + 1
        item_id = pagination_item_key(item)
        if len(item_id) > 120:  # id-less item: key is the whole JSON; keep only the position
            item_id = f"pos:{position}"
        references.append({"pos": position, "id": item_id})
    return references


def _find_ledger_entry(
    ledger: list[dict[str, Any]], *, call_id: str = "",
    plugin: str = "", operation: str = "",
) -> dict[str, Any] | None:
    for entry in reversed(ledger):
        if not isinstance(entry, dict):
            continue
        if call_id:
            if str(entry.get("call_id") or "") == call_id:
                return entry
            continue
        if plugin and str(entry.get("plugin") or "") == plugin and (
            not operation or str(entry.get("operation") or "") == operation
        ):
            return entry
    return None


async def save_memory(session_id: str, state: dict) -> None:
    """Save agent memory for a session with versioned CAS (legacy compatibility)."""
    if not session_id:
        return
    try:
        tenant_id = str(state.get("tenant_id") or settings.DEFAULT_TENANT_ID)[:64]
        lua = None
        try:
            lua = await get_lua_manager()
        except Exception as exc:
            # Redis is an acceleration layer; the PostgreSQL snapshot below is
            # still written when the agent can build the state payload.
            logger.warning("agent_memory_redis_unavailable error_type=%s", type(exc).__name__)

        # Build memory payload
        params = state.get("tool_params") or {}
        active_ids = params.get("doc_ids") or params.get("document_ids") or []
        if isinstance(active_ids, str):
            active_ids = [active_ids]
        active_ids = [str(v) for v in active_ids if str(v).strip()]
        if not active_ids:
            for row in state.get("evidence") or []:
                if isinstance(row, dict) and row.get("doc_id"):
                    active_ids.append(str(row["doc_id"]))
                    if len(active_ids) >= settings.MAX_DOCUMENT_SELECTION:
                        break
        active_ids = list(dict.fromkeys(active_ids))[:settings.MAX_DOCUMENT_SELECTION]
        intent = str(state.get("intent") or "")
        is_follow_up = intent == "follow_up"
        cancel_pending = bool(state.get("cancel_pending")) or (
            is_follow_up
            and str(state.get("target") or "").strip().casefold() in {"cancel", "decline", "dismiss"}
        )
        is_document_operation = intent == "document_operation"
        is_knowledge_answer = intent == "knowledge_qa" and "knowledge_base" in set(state.get("sources") or [])
        tool_params = state.get("tool_params") or {}
        pending_selection = {}
        if str(state.get("selected_tool") or "") == "list_knowledge_documents" and tool_params.get("candidate_doc_ids"):
            pending_selection = {
                "sources": list(state.get("sources") or []),
                "target": str(state.get("target") or "")[:300],
                "operation": str(state.get("operation") or "")[:40],
                "retrieval_query": str(state.get("query_transformed") or state.get("target") or "")[:500],
                "subqueries": list(state.get("plan", {}).get("subqueries") or [])[:3],
                "entities": dict(state.get("entities") or {}),
                "tasks": list((state.get("plan") or {}).get("tasks") or [])[:6],
            }
        turn_started_at = float(state.get("turn_started_at") or time.time())
        turn_key = str(state.get("trace_id") or uuid.uuid4().hex)[:64]
        memory_data = {
            "active_document_ids": list(dict.fromkeys(active_ids)),
            "active_sources": list(state.get("sources") or []),
            "active_target": str(state.get("target") or "")[:300],
            "last_intent": intent,
            "last_operation": str(state.get("operation") or ""),
            "last_entities": dict(state.get("entities") or {}),
            "pending_selection": pending_selection,
            "turn_started_at": turn_started_at,
            "turn_key": turn_key,
            "updated_at": datetime.fromtimestamp(turn_started_at, timezone.utc).isoformat(),
        }

        envelopes = state.get("envelopes") or []

        # Record the actual outcome for this turn. A turn with one successful
        # capability and one failed/partial capability is not a full success.
        statuses = [
            str(env.get("status") or "unknown").strip().lower()
            for env in envelopes if isinstance(env, dict)
        ]
        successful_statuses = {"success", "ok", "empty"}
        failed_statuses = {"error", "failed", "timeout", "rate_limited", "not_connected", "capability_not_available", "rejected"}
        uncertain_statuses = {"unknown", "in_progress", "awaiting_confirmation", "confirmation_required"}
        has_success = any(status in successful_statuses or status == "partial" for status in statuses)
        has_failure = any(status in failed_statuses for status in statuses)
        has_partial = "partial" in statuses
        has_uncertain = any(status in uncertain_statuses for status in statuses)
        if not statuses or has_uncertain:
            workflow_outcome = "unknown"
        elif has_partial or (has_success and has_failure):
            workflow_outcome = "partial"
        elif has_failure:
            workflow_outcome = "failed"
        elif all(status in successful_statuses for status in statuses):
            workflow_outcome = "success"
        else:
            workflow_outcome = "unknown"
        outcome_capabilities: list[str] = []
        for env in envelopes:
            if not isinstance(env, dict):
                continue
            metadata = env.get("metadata") if isinstance(env.get("metadata"), dict) else {}
            direct_id = str(env.get("tool_id") or metadata.get("tool_id") or "").strip()
            plugin_name = str(env.get("plugin") or metadata.get("plugin") or "").strip()
            tool_name = str(env.get("tool_name") or metadata.get("tool_name") or "").strip()
            capability_id = direct_id or (f"{plugin_name}.{tool_name}" if plugin_name and tool_name else "")
            if capability_id and capability_id not in outcome_capabilities:
                outcome_capabilities.append(capability_id[:160])
            if len(outcome_capabilities) >= 24:
                break
        previous_outcomes = dict((state.get("memory") or {}).get("workflow_outcomes") or {})
        previous_outcomes[turn_key] = {
            "outcome": workflow_outcome,
            "capability_ids": outcome_capabilities,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        memory_data["workflow_outcomes"] = dict(list(previous_outcomes.items())[-20:])

        # ------------------------------------------------------------------ #
        # CALL LEDGER — written for every turn that produced successful/partial
        # results from ANY source type (plugin OR document).                  #
        # ------------------------------------------------------------------ #
        previous_mem: dict = {}
        previous_version = 0
        _need_prev = True

        async def _load_prev() -> dict:
            nonlocal previous_mem, previous_version, _need_prev
            if _need_prev:
                _need_prev = False
                previous_mem, previous_version = await _load_memory_versioned(
                    session_id, tenant_id, str(state.get("user_id") or "_legacy")
                )
            return previous_mem

        plugin_envelopes = [
            env for env in envelopes
            if isinstance(env, dict)
            and env.get("source_type") == "PLUGIN"
            and env.get("status") in ("success", "partial")
        ]

        # ------------------------------------------------------------------ #
        # Turn counter: increment from previous memory.                       #
        # ------------------------------------------------------------------ #
        prev = await _load_prev()
        # Use the snapshot loaded at request start, not the latest snapshot at
        # save time. Concurrent requests share their starting turn sequence; a
        # delayed older request cannot advance the sequence after a newer turn.
        starting_memory = state.get("memory") if isinstance(state.get("memory"), dict) else {}
        turn_id = int(starting_memory.get("turn_id") or 0) + 1
        memory_data["turn_id"] = turn_id
        if cancel_pending:
            # Declining a continuation removes only the pending page offer. Keep
            # the previous result's semantic context available for later turns.
            for key in ("active_sources", "active_target", "last_operation"):
                if prev.get(key) not in (None, "", []):
                    memory_data[key] = prev[key]

        existing_ledger: list[dict] = [
            dict(entry) for entry in prev.get("call_ledger") or []
            if isinstance(entry, dict)
        ]
        for entry in existing_ledger:
            if "page_items" in entry and (entry.get("page_items") or not entry.get("all_page_items")):
                entry.pop("all_page_items", None)
        new_entries: list[dict] = []

        # ------------------------------------------------------------------ #
        # Per-source last_result dict (D): keyed by source/tool_id.           #
        # ------------------------------------------------------------------ #
        per_source_last: dict[str, dict] = dict(prev.get("per_source_last") or {})

        if plugin_envelopes:
            from package.app.plugins.registry import plugin_registry
            from package.app.agent.capability_catalog import CapabilityCatalog
            try:
                catalog = CapabilityCatalog.from_registry(plugin_registry)
            except Exception:
                catalog = None

            for env in plugin_envelopes:
                data = env.get("data") or {}
                if not isinstance(data, dict):
                    continue

                meta = env.get("metadata") or {}
                plugin_src = str(meta.get("plugin") or env.get("source_id") or "")
                tool_name = str(env.get("tool") or "")
                tool_id_full = f"{plugin_src}.{tool_name}"

                # Determine tool category for sanitization (G).
                tool_category = "READ"
                cap = catalog.get(tool_id_full) if catalog else None
                if cap:
                    tool_category = str(getattr(cap.category, "value", cap.category) or "READ").upper()

                # Resolve raw arguments from execution_steps by node_id (E).
                _raw_args: dict = {}
                _raw_step: dict = {}
                env_node_id = str((env.get("metadata") or {}).get("node_id") or "")
                for step in state.get("execution_steps") or []:
                    if not isinstance(step, dict):
                        continue
                    if env_node_id and str(step.get("node_id") or "") == env_node_id:
                        _raw_step = step
                        _raw_args = dict(step.get("arguments") or {})
                        break
                    if (
                        not env_node_id
                        and str(step.get("plugin") or "") == plugin_src
                        and str(step.get("tool_name") or "") == tool_name
                    ):
                        _raw_step = step
                        _raw_args = dict(step.get("arguments") or {})
                        break

                sanitized_args = _sanitize_args(_raw_args, tool_category, cap)

                result_schema = cap.result_schema if cap is not None else None
                declared_fields = (
                    result_schema.get("x-row-collections")
                    if isinstance(result_schema, dict) else None
                )
                collection_fields = tuple(
                    str(name) for name in declared_fields
                    if isinstance(name, str) and name
                ) if isinstance(declared_fields, list) else ("items",)
                items_raw: list[dict[str, Any]] = []
                is_list_result = False
                for collection_name in collection_fields:
                    collection = data.get(collection_name)
                    if isinstance(collection, list):
                        items_raw = [item for item in collection if isinstance(item, dict)]
                        is_list_result = True
                        break

                next_page_token = (
                    str(data["next_page_token"]) if data.get("next_page_token") else None
                )
                page_number = int(data.get("pages_fetched") or 1)

                # ---------------------------------------------------------- #
                # Accumulate shown_so_far and shown_item_ids from the ledger  #
                # entry with the SAME call_id lineage (E/J).                  #
                # For a fresh call, find the most recent entry for this        #
                # tool_id that was produced in the PREVIOUS turn (not this     #
                # one), so two same-tool calls in one turn each get their own  #
                # fresh entry.                                                 #
                # ---------------------------------------------------------- #
                prev_entry: dict | None = None
                # Check if this is a continuation: the planner emitted
                # follow_up_mode=next_page for this tool.
                _is_continuation = False
                for step in state.get("execution_steps") or []:
                    if not isinstance(step, dict):
                        continue
                    step_node = str(step.get("node_id") or "")
                    if env_node_id and step_node != env_node_id:
                        continue
                    if str(step.get("plugin") or "") == plugin_src and str(step.get("tool_name") or "") == tool_name:
                        _is_continuation = str(step.get("follow_up_mode") or "") == "next_page"
                        break

                if _is_continuation:
                    # The validated planner has already resolved the exact result
                    # lineage. Carry that call_id through ExecutionStep and use it
                    # here; never infer a page chain from the newest same-tool row.
                    _continued_call_id = ""
                    for _step in state.get("execution_steps") or []:
                        if not isinstance(_step, dict):
                            continue
                        if env_node_id and str(_step.get("node_id") or "") != env_node_id:
                            continue
                        if (str(_step.get("plugin") or "") == plugin_src
                                and str(_step.get("tool_name") or "") == tool_name):
                            _continued_call_id = str(_step.get("ledger_call_id") or "")
                            break
                    if _continued_call_id:
                        # A continuation can occur in the same model turn as its
                        # first page. Search this turn's staged entries before the
                        # persisted prior-turn ledger, preserving exact call lineage.
                        lineage_entries = [*existing_ledger, *new_entries]
                        prev_entry = next(
                            (entry for entry in reversed(lineage_entries)
                             if isinstance(entry, dict)
                             and str(entry.get("call_id") or "") == _continued_call_id
                             and str(entry.get("tool_id") or "") == tool_id_full
                             and not entry.get("superseded")),
                            None,
                        )
                    if prev_entry is None:
                        logger.warning(
                            "ledger_continuation_lineage_missing tool_id=%s call_id_present=%s",
                            tool_id_full, bool(_continued_call_id),
                        )
                    else:
                        # Each model-selected tool call fetches one page. Providers
                        # that report pages_fetched=1 per request must not reset the
                        # cumulative page index on every continuation.
                        page_number = int(prev_entry.get("page_number") or 1) + 1

                prev_shown_so_far = int((prev_entry or {}).get("shown_so_far") or 0)
                prev_shown_ids: list[str] = list((prev_entry or {}).get("shown_item_ids") or [])

                if is_list_result:
                    new_ids = [pagination_item_key(item) for item in items_raw]
                    dup_ids = set(prev_shown_ids)
                    unique_items = [
                        item for item, iid in zip(items_raw, new_ids) if iid not in dup_ids
                    ]
                    unique_ids = [iid for iid in new_ids if iid not in dup_ids]
                    shown_so_far = prev_shown_so_far + len(unique_items)
                    all_shown_ids = (prev_shown_ids + unique_ids)[-_LEDGER_MAX_SHOWN_IDS:]
                    page_items = [
                        _ledger_page_item(item, prev_shown_so_far + i + 1)
                        for i, item in enumerate(unique_items[:_LEDGER_MAX_PAGE_ITEMS])
                    ]
                    page_items_omitted = max(0, len(unique_items) - len(page_items))
                    # D3 FIX: keep ONE bounded copy per item {pos, id, title, source}.
                    # Do NOT store all_page_items as a separate duplicate copy.
                    # The ledger entry's page_items IS the bounded per-page record.
                    # For cross-page accumulation, the planner digest reads all entries.
                else:
                    # Non-list result (count, single object, text) — still addressable.
                    if data:
                        single = _ledger_page_item({k: v for k, v in data.items()}, prev_shown_so_far + 1)
                        page_items = [single]
                        unique_ids = [pagination_item_key(data)]
                        unique_items = [data]
                        shown_so_far = prev_shown_so_far + 1
                        all_shown_ids = (prev_shown_ids + unique_ids)[-_LEDGER_MAX_SHOWN_IDS:]
                    else:
                        unique_items = []
                        unique_ids = []
                        shown_so_far = prev_shown_so_far
                        all_shown_ids = list(prev_shown_ids)
                        page_items = []
                    page_items_omitted = 0

                total_estimate = (
                    int(data["total_known"]) if data.get("total_known") is not None
                    else int(data.get("total") or data.get("count") or 0) or None
                )
                has_more = bool(next_page_token)

                call_id = str(_raw_step.get("result_call_id") or uuid.uuid4())
                entry: dict = {
                    "call_id": call_id,
                    "pagination_scope_hash": str(_raw_step.get("pagination_scope_hash") or ""),
                    "plugin": plugin_src,
                    "tool_id": tool_id_full,
                    "entity_types": list(cap.produces or ()) if cap else [],
                    "category": str(cap.category).upper() if cap else "",
                    "arguments": sanitized_args,
                    "next_page_token": next_page_token,
                    "page_number": page_number,
                    "shown_in_page": len(unique_items) if is_list_result else 0,
                    "shown_so_far": shown_so_far,
                    "total_estimate": total_estimate,
                    "has_more": has_more,
                    "shown_item_ids": all_shown_ids,
                    "page_items": page_items,
                    "page_items_omitted": page_items_omitted,
                    "operation": str(state.get("operation") or ""),
                    "sources": list(state.get("sources") or []),
                    "target": str(state.get("target") or "")[:300],
                    "turn_id": turn_id,
                    "turn_key": turn_key,
                    "result_status": str(env.get("status") or "unknown").lower(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    # Non-list result fields (C).
                    "is_list_result": is_list_result,
                    "result_collection_field": next((
                        collection_name for collection_name in collection_fields
                        if isinstance(data.get(collection_name), list)
                    ), ""),
                    "result_summary": {} if is_list_result else {
                        k: v for k, v in data.items()
                        if k not in set(collection_fields) and not isinstance(v, (list, dict))
                    },
                }
                new_entries.append(entry)

                # Item 3: mark the continued entry as superseded.
                if _is_continuation and prev_entry is not None:
                    prev_entry["superseded"] = True
                    prev_entry["superseded_by"] = call_id
                    prev_entry["has_more"] = False
                    prev_entry["next_page_token"] = None

                # Structured logging (Step 0).
                logger.info(
                    "ledger_write tool_id=%s call_id=%s has_more=%s token_present=%s "
                    "shown_so_far=%d is_continuation=%s arg_keys=%s",
                    tool_id_full, call_id, has_more,
                    bool(next_page_token), shown_so_far, _is_continuation,
                    sorted(sanitized_args.keys()),
                )

                # Keep each capability's last result independently. A plugin can
                # expose several read tools in one turn; indexing by plugin alone
                # allowed a later tool to overwrite an earlier tool's references.
                per_source_last[tool_id_full] = {
                    "source": plugin_src,
                    "tool_id": tool_id_full,
                    "call_id": call_id,
                    "operation": str(state.get("operation") or ""),
                    "items": _compact_item_references(page_items),
                    "has_more": has_more,
                    **({"next_page_token": next_page_token} if next_page_token else {}),
                    **({"arguments": sanitized_args} if sanitized_args else {}),
                }

        # ------------------------------------------------------------------ #
        # Document / knowledge-base result handle (C).                       #
        # Stores doc_ids and evidence items for ordinal/attribute resolution. #
        # Note: chunk_cursor-based document continuation is not supported     #
        # (document_ops does not return cursor data in the envelope).         #
        # ------------------------------------------------------------------ #
        doc_envelopes = [
            env for env in envelopes
            if isinstance(env, dict)
            and env.get("source_type") == "DOCUMENT"
            and env.get("status") in ("success", "partial")
        ]
        if doc_envelopes:
            evidence = state.get("evidence") or []
            # DOCUMENT tools can return structured items directly (for example a
            # document catalog), while semantic retrieval returns evidence rows.
            # Preserve only stable, non-content identity fields for future grounding.
            doc_items_by_id: dict[str, dict[str, Any]] = {}

            def _remember_doc_item(raw_item: Any) -> None:
                if not isinstance(raw_item, dict):
                    return
                doc_id = str(raw_item.get("doc_id") or raw_item.get("document_id") or raw_item.get("id") or "").strip()
                if not doc_id:
                    return
                current = doc_items_by_id.get(doc_id, {})
                doc_items_by_id[doc_id] = {
                    **current,
                    "doc_id": doc_id,
                    **({"source": str(raw_item.get("source") or raw_item.get("title") or raw_item.get("name") or "")[:255]}),
                    **({"status": str(raw_item.get("status") or "")[:80]} if raw_item.get("status") is not None else {}),
                    **({"file_type": str(raw_item.get("file_type") or "")[:80]} if raw_item.get("file_type") is not None else {}),
                    **({"file_size": raw_item.get("file_size")} if isinstance(raw_item.get("file_size"), (int, float)) else {}),
                }

            for row in evidence:
                _remember_doc_item(row)
            for env in doc_envelopes:
                data = env.get("data") if isinstance(env.get("data"), dict) else {}
                declared_collections = env.get("_provenance_result_collection_fields")
                collection_fields = (
                    tuple(str(name) for name in declared_collections if isinstance(name, str) and name)
                    if isinstance(declared_collections, list) and declared_collections
                    else ("items",)
                )
                for collection_name in collection_fields:
                    collection = data.get(collection_name)
                    if isinstance(collection, list):
                        for item in collection:
                            _remember_doc_item(item)
                metadata = env.get("metadata") if isinstance(env.get("metadata"), dict) else {}
                for doc_id in metadata.get("doc_ids") or []:
                    _remember_doc_item({"doc_id": doc_id})
                for doc_id in data.get("doc_ids") or []:
                    _remember_doc_item({"doc_id": doc_id})
            for doc_id in active_ids:
                _remember_doc_item({"doc_id": doc_id})

            doc_items = [
                {"pos": index + 1, **item}
                for index, item in enumerate(list(doc_items_by_id.values())[:20])
            ]
            doc_ids_for_ledger = list(doc_items_by_id)
            doc_call_id = str(uuid.uuid4())
            doc_entry: dict = {
                "call_id": doc_call_id,
                "plugin": "knowledge_base",
                "tool_id": "knowledge_base.document_operation",
                "entity_types": ["knowledge_document"],
                "category": "READ",
                "arguments": {
                    "doc_ids": list(dict.fromkeys(active_ids)),
                    "retrieval_query": str(state.get("query_transformed") or state.get("target") or "")[:500],
                    "operation": str(state.get("operation") or ""),
                },
                "next_page_token": None,
                "page_number": 1,
                "shown_in_page": len(doc_items),
                "shown_so_far": len(doc_items),
                "total_estimate": None,
                "has_more": False,  # doc continuation not supported
                "shown_item_ids": doc_ids_for_ledger,
                "page_items": doc_items,
                "operation": str(state.get("operation") or ""),
                "sources": list(state.get("sources") or []),
                "target": str(state.get("target") or "")[:300],
                "turn_id": turn_id,
                "turn_key": turn_key,
                "result_status": "partial" if any(str(env.get("status") or "").lower() == "partial" for env in doc_envelopes) else "success",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "is_list_result": True,
                "result_summary": {},
                "doc_ids": doc_ids_for_ledger,
            }
            new_entries.append(doc_entry)
            per_source_last["knowledge_base"] = {
                "source": "knowledge_base",
                "tool_id": "knowledge_base.document_operation",
                "call_id": doc_call_id,
                "operation": str(state.get("operation") or ""),
                "items": _compact_item_references(doc_items),
                "has_more": False,
                "doc_ids": doc_ids_for_ledger,
            }
            memory_data["last_result"] = {
                "source": "knowledge_base",
                "call_id": doc_call_id,
                "operation": str(state.get("operation") or ""),
                "items": _compact_item_references(doc_items),
            }

        if new_entries:
            # Merge new entries into ledger; cap total size, evict oldest by turn
            # without breaking the latest turn's entries (L).
            updated_ledger = existing_ledger + new_entries
            if len(updated_ledger) > _LEDGER_MAX_ENTRIES:
                # Keep all entries from the current turn, evict oldest first.
                current_turn_entries = [e for e in updated_ledger if e.get("turn_id") == turn_id]
                older_entries = [e for e in updated_ledger if e.get("turn_id") != turn_id]
                keep_older = max(0, _LEDGER_MAX_ENTRIES - len(current_turn_entries))
                updated_ledger = older_entries[-keep_older:] + current_turn_entries
            memory_data["call_ledger"] = updated_ledger

            # Backward-compat: populate last_result from the most recent plugin entry.
            plugin_new = [e for e in new_entries if e.get("plugin") != "knowledge_base"]
            if plugin_new:
                most_recent = plugin_new[-1]
                memory_data["last_result"] = {
                    "source": most_recent["plugin"],
                    "call_id": most_recent["call_id"],
                    "operation": most_recent["operation"],
                    "items": _compact_item_references(most_recent["page_items"]),
                    **({"next_page_token": most_recent["next_page_token"]} if most_recent["next_page_token"] else {}),
                    **({"arguments": most_recent["arguments"]} if most_recent["arguments"] else {}),
                }
                memory_data["last_plugin_entities"] = {
                    "call_id": most_recent["call_id"],
                    "items": _compact_item_references(most_recent["page_items"]),
                }
                memory_data["last_plugin_source"] = most_recent["plugin"]

                # Legacy pending_continuation (kept for backward compat).
                tool_output = str(state.get("tool_output") or "")
                if tool_output.strip():
                    memory_data["pending_continuation"] = {
                        "intent": intent,
                        "operation": most_recent["operation"],
                        "sources": most_recent["sources"],
                        "target": most_recent["target"],
                        "tool_output_preview": tool_output[:400],
                        **({"next_page_token": most_recent["next_page_token"]} if most_recent["next_page_token"] else {}),
                        **({"arguments": most_recent["arguments"]} if most_recent["arguments"] else {}),
                    }

        # Preserve the ledger even when a turn is conversational or ambiguous.
        # Without this, a short confirmation classified as general_qa overwrites
        # the Redis document without the earlier results and their references.
        if not new_entries and existing_ledger:
            memory_data["call_ledger"] = existing_ledger

        # Per-source entries retain handles; the ledger owns the item payloads.
        ledger_for_refs = memory_data.get("call_ledger") or existing_ledger
        for source_entry in per_source_last.values():
            if not isinstance(source_entry, dict):
                continue
            canonical_entry = _find_ledger_entry(
                ledger_for_refs, call_id=str(source_entry.get("call_id") or ""),
            )
            canonical_items = _ledger_items(canonical_entry) if canonical_entry else []
            if canonical_items:
                source_entry["items"] = _compact_item_references(canonical_items)
        if per_source_last:
            memory_data["per_source_last"] = per_source_last

        # ------------------------------------------------------------------ #
        # UNIFIED PENDING STATE (B/5)                                         #
        # Written by the runtime; never by the LLM.                           #
        # Write a list of all continuable entries (one per source/call_id).   #
        # ------------------------------------------------------------------ #
        from package.app.agent.pending_state import build_pending_next_page

        # Collect all continuable entries from this turn.
        continuable_this_turn = [
            e for e in new_entries
            if e.get("has_more") and e.get("next_page_token")
            and e.get("plugin") != "knowledge_base"  # doc continuation not supported
        ]

        if continuable_this_turn:
            if len(continuable_this_turn) == 1:
                top = continuable_this_turn[0]
                new_pending: dict | None = build_pending_next_page(
                    source=top["plugin"],
                    tool_id=top["tool_id"],
                    ledger_call_id=top["call_id"],
                    turn_id=turn_id,
                )
            else:
                # Multiple continuable sources: store list so planner can clarify.
                new_pending = {
                    "kind": "next_page",
                    "multi": True,
                    "entries": [
                        {
                            "source": e["plugin"],
                            "tool_id": e["tool_id"],
                            "ledger_call_id": e["call_id"],
                        }
                        for e in continuable_this_turn
                    ],
                    "created_turn": turn_id,
                    "expires_after_turns": 2,
                }
        else:
            new_pending = None

        if new_pending:
            memory_data["pending"] = new_pending
            logger.info(
                "pending_state_written kind=%s multi=%s turn_id=%d entries=%d",
                new_pending.get("kind"), new_pending.get("multi", False),
                turn_id, len(continuable_this_turn),
            )
        else:
            # Keep a valid pending action across non-executing conversational turns.
            # A successful new search/result replaces it; an unsuccessful turn does
            # not silently discard a still-valid continuation. Pagination expiry is
            # enforced on read by pending_from_memory().
            from package.app.agent.pending_state import pending_from_memory
            prev_pending = pending_from_memory(prev, turn_id)
            if isinstance(prev_pending, dict) and (
                prev_pending.get("kind") == "write_confirmation"
                or (not cancel_pending and not new_entries)
            ):
                memory_data["pending"] = prev_pending

        # Preserve result context across every no-result turn, not only turns the
        # planner happened to label follow_up. Intent classification can be wrong
        # for terse confirmations, corrections or multilingual follow-ups; the
        # result ledger remains authoritative until replaced or expired.
        if "last_result" not in memory_data and prev.get("last_result"):
            memory_data["last_result"] = dict(prev["last_result"]) if isinstance(prev["last_result"], dict) else prev["last_result"]
        last_result = memory_data.get("last_result")
        if isinstance(last_result, dict):
            result_entry = _find_ledger_entry(
                ledger_for_refs,
                call_id=str(last_result.get("call_id") or ""),
                plugin=str(last_result.get("source") or ""),
                operation=str(last_result.get("operation") or ""),
            )
            canonical_items = _ledger_items(result_entry) if result_entry else []
            if canonical_items:
                last_result["call_id"] = str(result_entry.get("call_id") or "")
                last_result["items"] = _compact_item_references(canonical_items)
        if not cancel_pending and "pending_continuation" not in memory_data and prev.get("pending_continuation"):
            memory_data["pending_continuation"] = prev["pending_continuation"]
        if "last_plugin_entities" not in memory_data and prev.get("last_plugin_entities"):
            old_entities = prev["last_plugin_entities"]
            plugin_entry = None
            if isinstance(old_entities, dict):
                plugin_entry = _find_ledger_entry(
                    ledger_for_refs, call_id=str(old_entities.get("call_id") or ""),
                )
            if plugin_entry is None:
                plugin_entry = _find_ledger_entry(
                    ledger_for_refs, plugin=str(prev.get("last_plugin_source") or ""),
                )
            canonical_items = _ledger_items(plugin_entry) if plugin_entry else []
            if canonical_items:
                memory_data["last_plugin_entities"] = {
                    "call_id": str(plugin_entry.get("call_id") or ""),
                    "items": _compact_item_references(canonical_items),
                }
            else:
                memory_data["last_plugin_entities"] = old_entities
        if "last_plugin_source" not in memory_data and prev.get("last_plugin_source"):
            memory_data["last_plugin_source"] = prev["last_plugin_source"]
        if "last_entities" in memory_data and not memory_data["last_entities"] and prev.get("last_entities"):
            memory_data["last_entities"] = prev["last_entities"]
        if not memory_data.get("active_target") and prev.get("active_target"):
            memory_data["active_target"] = prev["active_target"]
        if not memory_data.get("pending_selection") and prev.get("pending_selection"):
            memory_data["pending_selection"] = prev["pending_selection"]
        if intent in {"general_qa", "ambiguous", "capability"} and prev.get("active_sources"):
            memory_data["active_sources"] = prev["active_sources"]
        if intent in {"general_qa", "ambiguous", "capability"} and prev.get("last_operation"):
            memory_data["last_operation"] = prev["last_operation"]

        if not memory_data["active_document_ids"] and (is_follow_up or is_document_operation):
            if prev.get("active_document_ids"):
                # D2 FIX: only carry forward active_document_ids when the latest
                # turn's source was knowledge_base (not a plugin).
                # Determine the most recent non-superseded ledger entry's source.
                _prev_ledger: list[dict] = prev.get("call_ledger") or []
                _latest_source = ""
                for _le in reversed(_prev_ledger):
                    if not _le.get("superseded"):
                        _latest_source = str(_le.get("plugin") or "")
                        break
                # Only carry forward if latest source was knowledge_base or unknown.
                if _latest_source in ("", "knowledge_base"):
                    memory_data["active_document_ids"] = prev["active_document_ids"]
                # else: latest was a plugin — do NOT carry forward doc ids (D2)
        if not (is_follow_up or is_document_operation or is_knowledge_answer):
            memory_data["active_document_ids"] = []

        # CAS against the version from which this payload was actually built.
        # On conflict, merge the latest Redis snapshot with this turn's ledger
        # additions; never relabel a stale snapshot with a newly fetched version.
        persist_snapshot = lua is None
        if lua is not None:
            try:
                base_version = int(previous_version or 0)
                new_version = base_version + 1
                session_state = SessionState(version=new_version, data=memory_data)
                success, actual_version, current_value = await lua.session_cas(
                    session_id, tenant_id,
                    expected_version=base_version,
                    new_value=session_state.to_json(),
                    new_version=new_version,
                    ttl=MEMORY_TTL,
                    user_id=str(state.get("user_id") or "_legacy"),
                )
                if success:
                    persist_snapshot = True
                elif current_value:
                    latest_state = SessionState.from_json(current_value)
                    merged_memory = _merge_memory_snapshots(latest_state.data, memory_data)
                    merged_version = int(actual_version or latest_state.version or 0) + 1
                    merged_state = SessionState(version=merged_version, data=merged_memory)
                    merged_ok, _, _ = await lua.session_cas(
                        session_id, tenant_id,
                        expected_version=int(actual_version or latest_state.version or 0),
                        new_value=merged_state.to_json(),
                        new_version=merged_version,
                        ttl=MEMORY_TTL,
                        user_id=str(state.get("user_id") or "_legacy"),
                    )
                    persist_snapshot = bool(merged_ok)
                    if persist_snapshot:
                        memory_data = merged_memory
                    else:
                        logger.warning("agent_memory_snapshot_skipped reason=concurrent_cas_conflict session=%s", session_id)
                else:
                    persist_snapshot = False
                    logger.warning("agent_memory_snapshot_skipped reason=cas_conflict_without_value session=%s", session_id)
            except Exception as exc:
                # Redis state is not known to be current. Do not write a possibly
                # stale Postgres snapshot over a newer concurrent turn.
                logger.warning("agent_memory_redis_save_failed error_type=%s", type(exc).__name__)
                persist_snapshot = False
        if persist_snapshot:
            await asyncio.to_thread(
                _save_memory_snapshot_sync, session_id, tenant_id,
                str(state.get("user_id") or "_legacy"), memory_data,
            )
    except Exception as exc:
        logger.warning("agent_memory_save_failed session=%s error_type=%s message=%s", session_id, type(exc).__name__, str(exc)[:200])
