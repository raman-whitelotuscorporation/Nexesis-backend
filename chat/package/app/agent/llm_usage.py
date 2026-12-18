"""Provider-reported token usage: one log line per LLM call and one per agent turn.

Metadata only (model, token counts, latency): never prompt or answer text.
Per-turn totals are accumulated in a ContextVar-held dict, so calls made from
tasks spawned during the turn (the planner loop, the answer step) are included.
Every function is best-effort and never raises: observability must not break chat.
"""
from __future__ import annotations

import contextvars
import logging
from typing import Any

from package.app.settings import settings

logger = logging.getLogger(__name__)

_TURN_USAGE: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar("llm_turn_usage", default=None)


def _int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _field(obj: Any, *names: str) -> Any:
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def extract_usage(usage: Any) -> tuple[int, int, int]:
    """(prompt, completion, cached) tokens from a LiteLLM/OpenAI usage object, a
    LangChain ``usage_metadata`` dict, or any dict with the same field names."""
    if usage is None:
        return 0, 0, 0
    prompt = _int(_field(usage, "prompt_tokens", "input_tokens"))
    completion = _int(_field(usage, "completion_tokens", "output_tokens"))
    details = _field(usage, "prompt_tokens_details", "input_token_details")
    cached = _int(_field(details, "cached_tokens", "cache_read")) if details is not None else 0
    return prompt, completion, cached or _int(_field(usage, "cache_read_input_tokens"))


def begin_turn_usage() -> dict[str, int]:
    """Start accumulating usage for the current agent turn."""
    acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    _TURN_USAGE.set(acc)
    return acc


def record_llm_usage(step: str, model: str, usage: Any, *, latency_ms: int | None = None) -> None:
    if not settings.LLM_USAGE_LOG_ENABLED:
        return
    try:
        prompt, completion, cached = extract_usage(usage)
        if not (prompt or completion):
            return
        acc = _TURN_USAGE.get()
        if acc is not None:
            acc["calls"] += 1
            acc["prompt_tokens"] += prompt
            acc["completion_tokens"] += completion
            acc["cached_tokens"] += cached
        logger.info(
            "llm_usage step=%s model=%s prompt_tokens=%d completion_tokens=%d cached_tokens=%d latency_ms=%s",
            step, str(model)[:80], prompt, completion, cached, latency_ms if latency_ms is not None else "-",
        )
    except Exception:
        logger.debug("llm_usage_record_failed", exc_info=True)


def log_turn_usage(session_id: str, acc: dict[str, int] | None) -> None:
    if not settings.LLM_USAGE_LOG_ENABLED or not acc or not acc.get("calls"):
        return
    try:
        logger.info(
            "llm_turn_usage session=%s calls=%d prompt_tokens=%d completion_tokens=%d cached_tokens=%d",
            session_id, acc["calls"], acc["prompt_tokens"], acc["completion_tokens"], acc["cached_tokens"],
        )
    except Exception:
        logger.debug("llm_turn_usage_log_failed", exc_info=True)
