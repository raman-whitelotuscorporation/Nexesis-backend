"""Opt-in prompt-cache breakpoints for providers that need explicit markers.

Providers with automatic prefix caching (OpenAI-style) need nothing: the prompt
layout (system prompt + summary first, history next, volatile current turn last,
window start anchored at the summary cursor) is already append-only between folds.
Providers such as Anthropic need ``cache_control`` blocks. Enable with
``PROMPT_CACHE_CONTROL_ENABLED=true`` only for models that accept them; unmarked
prompts are returned untouched.
"""
from __future__ import annotations

import copy
from typing import Any

from package.app.agent.context_budget import current_turn_index
from package.app.settings import settings

_BREAKPOINT = {"type": "ephemeral"}


def _mark(message: dict[str, Any]) -> bool:
    """Add a cache_control breakpoint to the message's last text block."""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        message["content"] = [{"type": "text", "text": content, "cache_control": dict(_BREAKPOINT)}]
        return True
    if isinstance(content, list) and content and isinstance(content[-1], dict):
        content[-1] = {**content[-1], "cache_control": dict(_BREAKPOINT)}
        return True
    return False


def apply_cache_breakpoints(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the system prompt and the end of the stable history (two breakpoints)."""
    if not settings.PROMPT_CACHE_CONTROL_ENABLED or not messages:
        return messages
    out = copy.deepcopy(messages)
    marked: set[int] = set()
    if out[0].get("role") == "system" and _mark(out[0]):
        marked.add(0)
    current = current_turn_index(out)
    stable_end = current - 1
    if stable_end > 0 and stable_end not in marked and not out[stable_end].get("tool_calls"):
        if out[stable_end].get("role") in {"user", "assistant"}:
            _mark(out[stable_end])
    return out
