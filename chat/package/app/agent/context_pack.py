"""Assemble everything the model should know about the conversation so far.

A ContextPack has three layers, in prompt order (most stable first, which keeps
the prompt prefix cache-friendly):

  1. summary_text  – hierarchical rolling summary (goes in the system prompt)
  2. history       – newest messages as real chat turns (token-budgeted)
  3. retrieved_text – older turns of this chat that match the new question
                      (volatile, so it rides with the current user message)

The two-pass assembly resolves a circularity: retrieval must exclude whatever the
verbatim window already shows, but the window's size depends on how much room
the retrieved block takes. Pass 1 reserves space and finds the window edge;
retrieval searches strictly older messages; pass 2 re-fits the window to the
actual retrieved size and drops any retrieved item the (possibly larger) window
now covers. Nothing falls in the gap between window and retrieval.
"""
from __future__ import annotations

import logging
import asyncio
from dataclasses import dataclass, field
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, HumanMessage

from package.app.agent.context_budget import (
    HistoryWindow, history_budget_tokens, render_retrieved, select_history_window,
)
from package.app.agent.history_context import _summary_text
from package.app.agent.token_estimate import chars_for_tokens, estimate_tokens
from package.app.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class ContextPack:
    summary_text: str = ""
    history: list[dict[str, str]] = field(default_factory=list)
    retrieved_text: str = ""
    window: HistoryWindow = field(default_factory=HistoryWindow)
    budget_tokens: int = 0
    summary_tokens: int = 0
    retrieved_tokens: int = 0
    retrieved_count: int = 0
    summary_cursor: int = 0  # id of the last message folded into the summary (window anchor)

    def stats(self) -> dict[str, int]:
        return {
            "budget": self.budget_tokens, "summary": self.summary_tokens,
            "retrieved": self.retrieved_tokens, "retrieved_items": self.retrieved_count,
            "history_messages": self.window.included, "history_tokens": self.window.tokens,
            "clipped": self.window.clipped, "dropped": self.window.dropped,
        }


def _retrieval_active() -> bool:
    return bool(settings.MESSAGE_INDEX_ENABLED and settings.CONTEXT_RETRIEVAL_ENABLED)


def _window_anchor(summary_cursor: int | None) -> int | None:
    """The verbatim window starts after the summary cursor (budget compaction only)."""
    if str(getattr(settings, "CONTEXT_COMPACTION_MODE", "budget") or "budget").lower() == "tail":
        return None  # legacy tail compaction folds early; anchoring would shrink the window
    return int(summary_cursor) if summary_cursor else None


def build_retrieval_query(messages: Sequence[BaseMessage], current_text: str) -> str:
    """Query text for semantic retrieval of older turns.

    A short or elliptical message ("and the budget?") carries almost no topic, so
    it embeds poorly on its own. Extend it with the previous user message(s), which
    usually name the topic. Purely length-based: no language-specific rules.
    """
    current = str(current_text or "").strip()
    limit = int(getattr(settings, "CONTEXT_RETRIEVAL_SHORT_QUERY_CHARS", 80))
    if not current or limit <= 0 or len(current) >= limit:
        return current[-1000:]
    previous = [
        str(m.content or "").strip()
        for m in list(messages)[:-1]
        if isinstance(m, HumanMessage) and str(m.content or "").strip()
    ]
    parts = [text[:300] for text in previous[-2:]] + [current]
    return "\n".join(parts)[-1000:]


def assemble_context_pack(
    messages: Sequence[BaseMessage],
    rolling_summary: dict[str, Any] | None,
    retrieved_hits: Sequence[dict[str, Any]] | None = None,
    *,
    prior_conversation_hits: Sequence[dict[str, Any]] | None = None,
    budget_tokens: int | None = None,
    reserve_retrieved: bool | None = None,
    summary_cursor: int | None = None,
) -> ContextPack:
    """Pure assembly. ``reserve_retrieved`` keeps room for hits not yet fetched."""
    budget = int(history_budget_tokens() if budget_tokens is None else max(0, budget_tokens))
    summary_cap_tokens = max(0, int(budget * settings.CONTEXT_SUMMARY_SHARE))
    summary_text = _summary_text(rolling_summary, max_chars=chars_for_tokens(summary_cap_tokens)) if summary_cap_tokens else ""
    summary_tokens = estimate_tokens(summary_text) if summary_text else 0

    retrieved_cap = int(budget * settings.CONTEXT_RETRIEVED_SHARE)
    hits = list(retrieved_hits or [])
    prior_hits = list(prior_conversation_hits or [])
    if reserve_retrieved is None:
        reserve_retrieved = False
    all_hits = [*prior_hits, *hits]
    prior_cap = min(retrieved_cap, int(settings.CROSS_SESSION_CONTEXT_MAX_TOKENS))
    prior_text = render_retrieved(prior_hits, prior_cap) if prior_hits and prior_cap else ""
    prior_tokens = estimate_tokens(prior_text) if prior_text else 0
    older_text = render_retrieved(hits, max(0, retrieved_cap - prior_tokens)) if hits else ""
    retrieved_text = "\n".join(part for part in (prior_text, older_text) if part)
    retrieved_tokens = estimate_tokens(retrieved_text) if retrieved_text else 0
    reserved = retrieved_cap if (reserve_retrieved and not all_hits) else retrieved_tokens

    anchor = _window_anchor(summary_cursor)
    window = select_history_window(
        messages, budget_tokens=max(0, budget - summary_tokens - reserved), min_message_id=anchor,
    )

    # Drop retrieved items the verbatim window already shows. Message ids are global,
    # so only hits from THIS conversation can be "covered"; hits from other chats
    # (cross-session recall) are never compared against this window.
    if hits and window.oldest_included_id is not None:
        covered = [
            h for h in hits
            if not h.get("other_chat") and int(h.get("id") or 0) >= window.oldest_included_id
        ]
        if covered:
            hits = [
                h for h in hits
                if h.get("other_chat") or int(h.get("id") or 0) < window.oldest_included_id
            ]
            prior_text = render_retrieved(prior_hits, prior_cap) if prior_hits and prior_cap else ""
            prior_tokens = estimate_tokens(prior_text) if prior_text else 0
            older_text = render_retrieved(hits, max(0, retrieved_cap - prior_tokens)) if hits else ""
            retrieved_text = "\n".join(part for part in (prior_text, older_text) if part)
            all_hits = [*prior_hits, *hits]
            retrieved_tokens = estimate_tokens(retrieved_text) if retrieved_text else 0

    return ContextPack(
        summary_text=summary_text, history=window.messages, retrieved_text=retrieved_text,
        window=window, budget_tokens=budget, summary_tokens=summary_tokens,
        retrieved_tokens=retrieved_tokens, retrieved_count=len(all_hits) if retrieved_text else 0,
        summary_cursor=int(summary_cursor or 0),
    )


async def build_context_pack(
    messages: Sequence[BaseMessage],
    rolling_summary: dict[str, Any] | None,
    *,
    tenant_id: str,
    user_id: str,
    session_id: str,
    query: str,
    budget_tokens: int | None = None,
    history_truncated: bool = False,
    summary_cursor: int | None = None,
) -> ContextPack:
    """Two-pass assembly with semantic retrieval of older turns (fail-open)."""
    cross_active = bool(settings.CROSS_SESSION_CONTEXT_ENABLED)
    first = assemble_context_pack(
        messages, rolling_summary, None, budget_tokens=budget_tokens,
        reserve_retrieved=(_retrieval_active() or cross_active), summary_cursor=summary_cursor,
    )
    prior_hits: list[dict[str, Any]] = []
    if cross_active:
        try:
            from package.app.agent.conversation_summary import retrieve_related_conversations_sync
            prior_hits = await asyncio.to_thread(
                retrieve_related_conversations_sync, tenant_id, user_id, session_id, query,
            )
        except Exception as exc:
            logger.warning("cross_session_context_failed error_type=%s", type(exc).__name__)
    if not _retrieval_active() or first.window.considered == 0:
        return assemble_context_pack(
            messages, rolling_summary, None, prior_conversation_hits=prior_hits,
            budget_tokens=budget_tokens, summary_cursor=summary_cursor,
        )
    try:
        from package.app.agent.message_index import retrieve_relevant_messages
        # Only messages strictly older than the verbatim window; if everything
        # fits in the window there is nothing older to retrieve.
        # ``history_truncated``: the loader hit its row cap, so older rows exist in
        # the database even though everything LOADED fits in the window.
        if (first.window.dropped <= 0 and not history_truncated) or first.window.oldest_included_id is None:
            return assemble_context_pack(
                messages, rolling_summary, None, prior_conversation_hits=prior_hits,
                budget_tokens=budget_tokens, summary_cursor=summary_cursor,
            )
        hits = await retrieve_relevant_messages(
            tenant_id, user_id, session_id, build_retrieval_query(messages, query),
            older_than_id=first.window.oldest_included_id,
        )
    except Exception as exc:  # retrieval must never break a chat turn
        logger.warning("context_retrieval_failed error_type=%s", type(exc).__name__)
        return assemble_context_pack(
            messages, rolling_summary, None, prior_conversation_hits=prior_hits,
            budget_tokens=budget_tokens, summary_cursor=summary_cursor,
        )
    return assemble_context_pack(
        messages, rolling_summary, hits, prior_conversation_hits=prior_hits,
        budget_tokens=budget_tokens, summary_cursor=summary_cursor,
    )
