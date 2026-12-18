"""Compact ledger digest for the planner prompt.

Replaces the raw memory dict dump (which was cut at max_chars=1800 mid-key).
Builds a structured, never-truncated-mid-key digest that fits within ~1500 chars
by dropping oldest entries first.

Covers D3 (compact digest, hard cap), D4 (all recent lists addressable),
D5 (structured reference field schema exposed to planner).
"""
from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_DIGEST_HARD_CAP = 1500  # chars; drop oldest entries first to stay under
_MAX_RECENT_ENTRIES = 4
_MAX_ITEMS_PER_ENTRY = 10
_TITLE_MAX = 60

# Fields that are heavy and must never appear in the planner digest.
_HIDDEN_FIELDS = frozenset({
    "page_items", "all_page_items", "shown_item_ids",
    "result_summary", "updated_at", "timestamps",
})


def result_chain(ledger: list[Any], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """All ledger pages of one paginated result set, oldest page first.

    Continuing a result ("show more") marks the earlier page ``superseded`` and links
    it to the new page with ``superseded_by``. Treating superseded pages as gone made
    items from earlier pages unreachable ("open the 3rd one" after loading page 2), so
    callers that resolve references must read the whole chain. Works from any page of
    the chain; stops safely on missing links or cycles (the ledger is bounded, so an
    older page may already have been evicted).
    """
    rows = [e for e in (ledger or []) if isinstance(e, dict)]
    by_id = {str(e["call_id"]): e for e in rows if e.get("call_id")}
    predecessor = {str(e["superseded_by"]): e for e in rows if e.get("superseded_by")}

    head = entry
    seen = {str(head.get("call_id") or "")}
    while head.get("superseded_by"):
        following = by_id.get(str(head["superseded_by"]))
        following_id = str((following or {}).get("call_id") or "")
        if following is None or following_id in seen:
            break
        seen.add(following_id)
        head = following

    # Fresh cycle guard for the backward walk: the page the caller started from is
    # legitimately revisited on the way back, so it must not count as already seen.
    seen = {str(head.get("call_id") or "")}
    chain = [head]
    cursor = str(head.get("call_id") or "")
    while cursor in predecessor:
        previous = predecessor[cursor]
        previous_id = str(previous.get("call_id") or "")
        if not previous_id or previous_id in seen:
            break
        seen.add(previous_id)
        chain.append(previous)
        cursor = previous_id
    chain.reverse()
    return chain


def chain_items(ledger: list[Any], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Every saved item of the entry's result set, in page order, one row per position."""
    items: list[dict[str, Any]] = []
    seen_positions: set[int] = set()
    for page in result_chain(ledger, entry):
        for item in page.get("page_items") or page.get("all_page_items") or []:
            if not isinstance(item, dict):
                continue
            pos = int(item.get("pos") or 0)
            if pos > 0:
                if pos in seen_positions:
                    continue
                seen_positions.add(pos)
            items.append(item)
    return items


def _item_line(item: dict[str, Any], pos_override: int | None = None, extra_id_fields: tuple[str, ...] = ()) -> str:
    """One-line item summary: pos|id-or-key|title[|name=value...] (<=60 chars title)."""
    pos = pos_override if pos_override is not None else int(item.get("pos") or 0)
    # Try common id fields
    item_id = (
        item.get("id") or item.get("key") or item.get("doc_id")
        or item.get("file_id") or item.get("event_id") or item.get("message_id")
        or item.get("thread_id") or item.get("channel_id") or item.get("team_id")
        or ""
    )
    # Try common title fields
    title = (
        item.get("subject") or item.get("title") or item.get("summary")
        or item.get("name") or item.get("displayName") or item.get("display_name")
        or item.get("source") or item.get("content_preview") or ""
    )
    title = str(title)[:_TITLE_MAX]
    item_id = str(item_id)[:40]
    base = f"{pos}|{item_id}|{title}"
    if not extra_id_fields:
        return base
    already_shown = {"id", "key", "doc_id", "file_id", "event_id", "message_id",
                     "thread_id", "channel_id", "team_id", "pos"}
    extras: list[str] = []
    for field in extra_id_fields:
        if field in already_shown:
            continue
        value = item.get(field)
        if value is not None and str(value).strip():
            extras.append(f"{field}={str(value)[:40]}")
            already_shown.add(field)
    return "|".join([base] + extras) if extras else base


def _entry_digest(entry: dict[str, Any], ledger: list[Any] | None = None) -> dict[str, Any]:
    """Compact single-entry digest for the planner."""
    # Collect items from page_items (preferred) or all_page_items
    raw_items: list[dict] = list(entry.get("page_items") or entry.get("all_page_items") or [])
    saved = chain_items(ledger, entry) if ledger else raw_items
    positions = [int(i.get("pos") or 0) for i in saved if isinstance(i, dict) and int(i.get("pos") or 0) > 0]
    items_summary = [
        _item_line(item) for item in raw_items[:_MAX_ITEMS_PER_ENTRY]
        if isinstance(item, dict)
    ]

    # Build args summary: filter/query text and ids, never tokens
    args = dict(entry.get("arguments") or {})
    # Continuation inputs were excluded by the registered capability schema
    # before the ledger write; do not maintain provider-specific field lists here.
    # Truncate long free-text values
    args_summary: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 80:
            args_summary[k] = v[:80] + "…"
        else:
            args_summary[k] = v

    return {
        "call_id": entry.get("call_id", ""),
        "turn": entry.get("turn_id", 0),
        "source": entry.get("plugin", ""),
        "tool_id": entry.get("tool_id", ""),
        "args": args_summary,
        "has_more": bool(entry.get("has_more")),
        "shown_so_far": entry.get("shown_so_far", 0),
        "items": items_summary,
        # Earlier pages stay addressable by reference={"call_id", "pos"} even though
        # only the first rows of the newest page are listed above.
        **({"saved_positions": f"{min(positions)}-{max(positions)}"}
           if positions and len(saved) > len(items_summary) else {}),
    }


def build_planner_memory_digest(memory: dict[str, Any]) -> str:
    """Build a compact, capped planner memory digest string.

    Structure (in order of priority):
    1. pending state (kind, source, tool_id, ledger_call_id, multi)
    2. recent_results: newest 4 ledger entries, newest first
    3. active source family

    Hard-capped at ~1500 chars by dropping oldest entries first.
    Never truncated mid-key.
    """
    if not isinstance(memory, dict):
        return "{}"

    digest: dict[str, Any] = {}

    # 1. Pending state (highest priority — always included)
    pending = memory.get("pending")
    if isinstance(pending, dict):
        p_kind = pending.get("kind", "")
        p_entry: dict[str, Any] | None = None
        if p_kind == "next_page":
            p_entry = {"kind": p_kind, "source": pending.get("source", ""),
                       "tool_id": pending.get("tool_id", ""),
                       "ledger_call_id": pending.get("ledger_call_id", ""),
                       "multi": bool(pending.get("multi"))}
            if pending.get("multi"):
                p_entry["entries"] = [
                    {"source": e.get("source", ""), "tool_id": e.get("tool_id", ""), "ledger_call_id": e.get("ledger_call_id", "")}
                    for e in (pending.get("entries") or [])[:6]
                ]
        elif p_kind == "write_confirmation":
            p_entry = {"kind": p_kind, "source": pending.get("source", ""),
                       "tool_id": pending.get("tool_id", "")}
        # Ignore legacy offer_action/clarification flags: earlier versions could
        # manufacture them from an ordinary follow-up answer rather than an offer.
        if p_entry is not None:
            digest["pending"] = p_entry

    # 2. Recent results from ledger (newest 4, newest first)
    ledger: list[dict] = memory.get("call_ledger") or []
    # All entries (not just continuable) — D4: every list stays addressable
    non_superseded = [e for e in reversed(ledger) if not e.get("superseded")]
    recent = non_superseded[:_MAX_RECENT_ENTRIES]
    if recent:
        digest["recent_results"] = [_entry_digest(e, ledger) for e in recent]

    # 3. Active source family
    active_sources = list(memory.get("active_sources") or [])
    if active_sources:
        digest["active_sources"] = active_sources

    # Active document ids (presence signals document context)
    active_doc_ids = list(memory.get("active_document_ids") or [])
    if active_doc_ids:
        digest["active_document_ids"] = active_doc_ids[:10]

    # Serialize and enforce hard cap by dropping oldest recent_results entries
    serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= _DIGEST_HARD_CAP:
        return serialized

    # Drop oldest entries from recent_results until under cap
    recent_list: list[dict] = list(digest.get("recent_results") or [])
    while len(recent_list) > 0 and len(serialized) > _DIGEST_HARD_CAP:
        recent_list.pop()  # drop oldest (last in newest-first list)
        if recent_list:
            digest["recent_results"] = recent_list
        else:
            digest.pop("recent_results", None)
        serialized = json.dumps(digest, ensure_ascii=False, separators=(",", ":"))

    return serialized


def result_handles_text(memory: dict[str, Any] | None, *, max_chars: int = 6000) -> str:
    """Addressable saved results for the agent: position, identifier, title and page token.

    Unlike the digest above, identifiers and continuation tokens are shown, because the
    agent model resolves references ("the third one", "next page") itself and passes the
    identifiers and ``next_page_token`` back through the tools. Newest result sets come
    first; when the budget is exhausted the oldest rows of a set are dropped and the
    omission is stated so the model does not guess about rows it was not shown.
    """
    ledger = [e for e in ((memory or {}).get("call_ledger") or []) if isinstance(e, dict)]
    active = [e for e in reversed(ledger) if not e.get("superseded")][:_MAX_RECENT_ENTRIES + 4]

    # Build alias_fields: tool_id -> extra id field names from entity_id_fields
    # plus fields of same-plugin capabilities whose entity_params intersect entry entity_types.
    alias_fields: dict[str, tuple[str, ...]] = {}
    try:
        from package.app.plugins.registry import plugin_registry
        from package.app.agent.capability_catalog import CapabilityCatalog
        catalog = CapabilityCatalog.from_registry(plugin_registry)
        # Collect all capabilities grouped by plugin prefix for cross-tool lookup.
        all_caps = {tid: catalog.get(tid) for e in active for tid in [str(e.get("tool_id") or "")]}
        # Also gather every capability in each plugin that appears in active entries.
        plugin_names = {str(e.get("plugin") or "") for e in active if e.get("plugin")}
        plugin_caps: dict[str, list] = {p: [] for p in plugin_names}
        for cap_id in (getattr(catalog, "_index", None) or {}):
            prefix = str(cap_id).partition(".")[0]
            if prefix in plugin_caps:
                cap = catalog.get(cap_id)
                if cap is not None:
                    plugin_caps[prefix].append(cap)
        for entry in active:
            tool_id = str(entry.get("tool_id") or "")
            if not tool_id or tool_id in alias_fields:
                continue
            fields: set[str] = set()
            cap = catalog.get(tool_id)
            if cap and cap.entity_id_fields:
                for fs in cap.entity_id_fields.values():
                    fields.update(fs)
            # Cross-tool: add alias fields from same-plugin caps whose entity_params
            # values intersect this entry's entity_types.
            entry_entity_types = set(entry.get("entity_types") or [])
            plugin_name = str(entry.get("plugin") or "")
            for sibling in plugin_caps.get(plugin_name, []):
                if sibling.entity_id_fields and sibling.entity_params:
                    sibling_entity_types = set((sibling.entity_params or {}).values())
                    if sibling_entity_types & entry_entity_types:
                        for fs in sibling.entity_id_fields.values():
                            fields.update(fs)
            alias_fields[tool_id] = tuple(fields)
    except Exception:
        pass

    blocks: list[str] = []
    used = 0
    omitted = 0
    for entry in active:
        rows = [r for r in chain_items(ledger, entry) if isinstance(r, dict)]
        args = {
            k: (v[:80] + "…" if isinstance(v, str) and len(v) > 80 else v)
            for k, v in dict(entry.get("arguments") or {}).items()
        }
        head = f"call_id={entry.get('call_id', '')} tool={entry.get('tool_id', '')} args={json.dumps(args, ensure_ascii=False, default=str)}"
        token = str(entry.get("next_page_token") or "")
        if entry.get("has_more") and token:
            head += f" more_pages_available=true next_page_token={token}"
        summary = entry.get("result_summary")
        lines: list[str] = []
        if rows:
            budget = max(0, max_chars - used - len(head) - 80)
            kept: list[str] = []
            extras = alias_fields.get(str(entry.get("tool_id") or ""), ())
            for row in reversed(rows):
                line = _item_line(row, extra_id_fields=extras)
                if len(line) + 1 > budget:
                    break
                kept.append(line)
                budget -= len(line) + 1
            omitted += len(rows) - len(kept)
            lines = list(reversed(kept))
        elif isinstance(summary, dict) and summary:
            lines = [json.dumps(summary, ensure_ascii=False, default=str)[:400]]
        block = "\n".join([head] + lines)
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block) + 2
    if omitted:
        blocks.append(
            f"{omitted} older saved rows are not listed; look the item up again instead of guessing."
        )
    return "\n\n".join(blocks)


_FOLLOW_UP_REFERENCE_WORDS = frozenset({
    "it", "its", "they", "them", "these", "those", "that", "this", "one",
    "ones", "above", "previous", "earlier", "second", "third",
    "fourth", "first", "next", "another", "more", "again", "continue",
    "remaining", "expand",
})


# Results saved this recently mean the user is still working with them: a follow-up such as "the
# second one" (in any language) may refer to them without a keyword we could match, so the
# handles are always offered. The lexical/reference gate below only prunes STALE results.
_ACTIVE_WORK_SECONDS = 30 * 60


def _updated_within(row: dict[str, Any], seconds: int) -> bool:
    raw = str(row.get("updated_at") or "")
    if not raw:
        return False
    try:
        from datetime import datetime, timezone, timedelta
        stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - stamp <= timedelta(seconds=seconds)
    except (TypeError, ValueError, OverflowError):
        return False


def should_include_result_handles(question: str, memory: dict[str, Any] | None) -> bool:
    """Return whether bounded saved results are relevant to this turn.

    This is intentionally a cheap lexical/follow-up gate: it does not mutate or
    delete the ledger and therefore preserves the ability to refer to older work
    later in the same conversation.
    """
    if not isinstance(memory, dict):
        return False
    ledger = [row for row in memory.get("call_ledger") or [] if isinstance(row, dict)]
    if not ledger:
        return False
    query = str(question or "").strip()
    if not query:
        return False
    live = next((row for row in reversed(ledger) if not row.get("superseded")), ledger[-1])
    if _updated_within(live, _ACTIVE_WORK_SECONDS):
        return True
    try:
        from sharedlib.memory_text import memory_terms
        query_terms = set(memory_terms(query))
        target_terms = set(memory_terms(str(memory.get("active_target") or "")))
        target_terms.update(memory_terms(str(memory.get("last_operation") or "")))
        for entry in ledger[-8:]:
            if entry.get("superseded"):
                continue
            target_terms.update(memory_terms(str(entry.get("target") or "")))
            target_terms.update(memory_terms(str(entry.get("operation") or "")))
            target_terms.update(memory_terms(str(entry.get("plugin") or "")))
            for key, value in (entry.get("arguments") or {}).items() if isinstance(entry.get("arguments"), dict) else []:
                if isinstance(value, (str, int, float)):
                    target_terms.update(memory_terms(str(value)[:120]))
            for item in (entry.get("page_items") or [])[:10]:
                if isinstance(item, dict):
                    for key in ("title", "name", "subject", "summary", "key", "id"):
                        target_terms.update(memory_terms(str(item.get(key) or "")[:120]))
        if query_terms and target_terms and len(query_terms.intersection(target_terms)) >= 1:
            return True
    except Exception:
        # A retrieval hint must never break the main agent path.
        pass

    words = set(str(query).casefold().replace("?", " ").replace(",", " ").split())
    has_reference = bool(words.intersection(_FOLLOW_UP_REFERENCE_WORDS))
    # Pronoun/ordinal references are only meaningful while the latest result is
    # reasonably fresh; lexical matches above can recall older ledger entries.
    if not has_reference:
        return False
    latest = next((row for row in reversed(ledger) if not row.get("superseded")), None)
    if latest is None:
        latest = ledger[-1]
    raw_updated = str(latest.get("updated_at") or "")
    if raw_updated:
        try:
            from datetime import datetime, timezone, timedelta
            stamp = datetime.fromisoformat(raw_updated.replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - stamp > timedelta(hours=24):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
    return True
