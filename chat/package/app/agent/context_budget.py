"""Token-budgeted, chat-native conversation context.

Design (how modern assistants manage long conversations)
--------------------------------------------------------
* History is sent to the model as REAL role-alternating chat messages, not as
  one flattened text blob. Newest messages are kept verbatim; older ones are
  head+tail clipped; the oldest fall out of the window.
* The budget is measured in tokens and derived from the model's context window
  (``CONTEXT_WINDOW``), capped for cost/latency by ``CONTEXT_HISTORY_MAX_TOKENS``.
* What falls out of the window is not lost: a rolling, hierarchical summary
  (stable system-prompt prefix) covers it, and semantically relevant old turns
  are retrieved on demand (see ``message_index.py``).
* Inside one agent turn, a guard compacts the OLDEST tool results when the whole
  prompt would exceed the window, so long tool loops cannot overflow.

Pure functions only: no I/O, so every rule here is unit-testable.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from package.app.agent.token_estimate import chars_for_tokens, estimate_tokens
from package.app.settings import settings

logger = logging.getLogger(__name__)

_CLIP_MARK = " […] "


# ── budgets ─────────────────────────────────────────────────────────────────────

def planner_context_window() -> int:
    """Planner model window: PLANNER_CONTEXT_WINDOW if set, else CONTEXT_WINDOW (read at call time)."""
    return int(getattr(settings, "PLANNER_CONTEXT_WINDOW_OVERRIDE", 0) or settings.CONTEXT_WINDOW)


def respond_context_window() -> int:
    """Answer model window: RESPOND_CONTEXT_WINDOW if set, else CONTEXT_WINDOW (read at call time)."""
    return int(getattr(settings, "RESPOND_CONTEXT_WINDOW_OVERRIDE", 0) or settings.CONTEXT_WINDOW)


def shared_context_window() -> int:
    """Window the SHARED conversation context must fit: the smaller of the two models.

    The planner and the answer model read the same context pack, so it is sized
    for the model with the smaller window (``PLANNER_CONTEXT_WINDOW`` /
    ``RESPOND_CONTEXT_WINDOW``; both default to ``CONTEXT_WINDOW``).
    """
    return max(1, min(planner_context_window(), respond_context_window()))


def input_budget_tokens(
    *, window: int | None = None, completion_tokens: int | None = None,
    fraction: float | None = None, safety_tokens: int = 256,
) -> int:
    """Return the hard input-token ceiling for one model request.

    Unlike the older history heuristic, this never invents a minimum budget that
    can exceed the provider's actual remaining context. Tool schemas are accounted
    for by the caller as fixed overhead. ``window`` defaults to the planner model's.
    """
    win = max(0, int(planner_context_window() if window is None else window))
    completion = max(1, int(
        completion_tokens if completion_tokens is not None
        else settings.PLANNER_MAX_TOKENS * 1.5
    ))
    ratio = float(fraction if fraction is not None else settings.CONTEXT_INTURN_MAX_FRACTION)
    ratio = min(0.99, max(0.05, ratio))
    available = win - completion - max(0, int(safety_tokens))
    return max(0, min(int(win * ratio), available))


def history_budget_tokens(*, window: int | None = None, completion_tokens: int | None = None) -> int:
    """Budget for summary, retrieval and prior turns, never above model input room.

    The history is shared by the planner and the answer model, so by default it is
    sized for the smaller of their two windows.
    """
    win = max(0, int(shared_context_window() if window is None else window))
    hard_input = input_budget_tokens(
        window=win, completion_tokens=completion_tokens,
        fraction=settings.CONTEXT_INPUT_FRACTION,
        safety_tokens=max(256, int(settings.CONTEXT_OVERHEAD_TOKENS)),
    )
    return max(0, min(int(settings.CONTEXT_HISTORY_MAX_TOKENS), hard_input, int(win * 0.5)))


def inturn_budget_tokens(*, window: int | None = None, completion_tokens: int | None = None) -> int:
    """Hard input ceiling for the planner prompt (planner window), before tool-schema overhead."""
    return input_budget_tokens(
        window=window, completion_tokens=completion_tokens,
        fraction=settings.CONTEXT_INTURN_MAX_FRACTION, safety_tokens=256,
    )


class PromptBudgetExceeded(RuntimeError):
    """The protected prompt content cannot fit the configured model context."""

    def __init__(self, estimated_tokens: int, available_tokens: int) -> None:
        self.estimated_tokens = int(estimated_tokens)
        self.available_tokens = int(available_tokens)
        super().__init__(
            f"prompt requires approximately {self.estimated_tokens} input tokens; "
            f"only {self.available_tokens} are available"
        )


# ── text helpers ────────────────────────────────────────────────────────────────

def clip_head_tail_tokens(text: str, max_tokens: int) -> str:
    """Bound text to ~max_tokens keeping the opening and the ending."""
    raw = str(text or "").strip()
    if max_tokens <= 0:
        return ""
    if estimate_tokens(raw) <= max_tokens:
        return raw
    budget_chars = max(40, chars_for_tokens(max_tokens) - len(_CLIP_MARK))
    tail = max(40, int(budget_chars * 0.4))
    head = max(0, budget_chars - tail)
    clipped = raw[:head].rstrip() + _CLIP_MARK + raw[-tail:].lstrip()
    # The estimator is conservative for ASCII but can under-count other scripts;
    # shrink until the estimate fits so the contract (never exceed) holds.
    while estimate_tokens(clipped) > max_tokens and head > 20:
        head = int(head * 0.85)
        tail = int(tail * 0.85)
        clipped = raw[:head].rstrip() + _CLIP_MARK + raw[-tail:].lstrip()
    return clipped


def _role(message: BaseMessage) -> str:
    return "assistant" if isinstance(message, AIMessage) else "user"


def message_id(message: BaseMessage) -> int | None:
    """Database id carried on the message (see agent.stream_agent_response)."""
    try:
        value = (getattr(message, "additional_kwargs", None) or {}).get("message_id")
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _conversational(messages: Iterable[BaseMessage]) -> list[BaseMessage]:
    return [
        m for m in messages
        if isinstance(m, (HumanMessage, AIMessage)) and str(m.content or "").strip()
    ]


# ── history window ──────────────────────────────────────────────────────────────

@dataclass
class HistoryWindow:
    messages: list[dict[str, str]] = field(default_factory=list)  # role/content, alternating
    included_ids: set[int] = field(default_factory=set)
    oldest_included_id: int | None = None
    considered: int = 0       # prior messages available
    included: int = 0         # prior messages represented in `messages`
    clipped: int = 0          # of those, how many were head+tail clipped
    tokens: int = 0

    @property
    def dropped(self) -> int:
        return max(0, self.considered - self.included)


def _normalise_alternation(items: list[tuple[str, str, int | None]]) -> list[tuple[str, str, int | None]]:
    """Merge consecutive same-role turns and make the window start with a user turn."""
    merged: list[tuple[str, str, int | None]] = []
    for role, content, mid in items:
        if merged and merged[-1][0] == role:
            prev_role, prev_content, prev_id = merged[-1]
            merged[-1] = (prev_role, prev_content + "\n\n" + content, prev_id if prev_id is not None else mid)
        else:
            merged.append((role, content, mid))
    while merged and merged[0][0] != "user":
        merged.pop(0)
    return merged


def select_history_window(
    messages: Sequence[BaseMessage],
    *,
    budget_tokens: int,
    verbatim_messages: int | None = None,
    older_message_max_tokens: int | None = None,
    min_message_id: int | None = None,
) -> HistoryWindow:
    """Choose the newest prior messages that fit ``budget_tokens``.

    The current user turn (a trailing HumanMessage) is excluded: callers send it
    separately. Newest ``verbatim_messages`` are never clipped below a generous
    per-message ceiling; older ones are head+tail clipped.

    ``min_message_id`` anchors the window start at the rolling-summary cursor:
    messages with an id at or below it are already represented by the summary and
    are not repeated verbatim. Because the cursor only moves when a fold happens,
    the window start is stable between folds, so the prompt prefix is append-only
    (prompt-cache friendly). If anchoring would leave nothing, it is ignored.
    """
    verbatim = int(verbatim_messages if verbatim_messages is not None else settings.CONTEXT_RECENT_VERBATIM_MESSAGES)
    older_cap = int(older_message_max_tokens if older_message_max_tokens is not None else settings.CONTEXT_OLDER_MESSAGE_MAX_TOKENS)
    recent_cap = max(older_cap * 4, 4000)

    prior = _conversational([m for m in messages if not isinstance(m, SystemMessage)])
    if prior and isinstance(prior[-1], HumanMessage):
        prior = prior[:-1]
    window = HistoryWindow(considered=len(prior))
    if not prior or budget_tokens <= 0:
        return window

    eligible = prior
    if min_message_id:
        anchored = [
            m for m in prior
            if message_id(m) is None or int(message_id(m)) > int(min_message_id)
        ]
        if anchored:
            eligible = anchored

    selected: list[tuple[str, str, int | None]] = []
    used = 0
    clipped = 0
    for index, message in enumerate(reversed(eligible)):
        text = str(message.content or "").strip()
        cap = recent_cap if index < verbatim else older_cap
        tokens = estimate_tokens(text)
        if tokens > cap:
            text = clip_head_tail_tokens(text, cap)
            tokens = estimate_tokens(text)
            clipped += 1
        remaining = budget_tokens - used
        if tokens > remaining:
            # Always keep at least the newest message, clipped to whatever is left.
            if not selected and remaining > 50:
                text = clip_head_tail_tokens(text, remaining)
                tokens = estimate_tokens(text)
                clipped += 1
            else:
                break
        selected.append((_role(message), text, message_id(message)))
        used += tokens + 4  # per-message framing overhead

    selected.reverse()
    normalised = _normalise_alternation(selected)
    window.messages = [{"role": role, "content": content} for role, content, _ in normalised]
    window.included_ids = {mid for _r, _c, mid in normalised if mid is not None}
    # Merged turns keep the earliest id, so "oldest" is the minimum retained id.
    ids = [mid for _r, _c, mid in selected if mid is not None]
    window.oldest_included_id = min(ids) if ids else None
    window.included = len(selected)
    window.clipped = clipped
    window.tokens = used
    return window


def attach_current_turn(history: list[dict[str, str]], current_user_content: str) -> list[dict[str, str]]:
    """Append the current user turn, merging if the history already ends on a user turn."""
    out = [dict(item) for item in history]
    if out and out[-1]["role"] == "user":
        out[-1] = {"role": "user", "content": out[-1]["content"] + "\n\n" + current_user_content}
    else:
        out.append({"role": "user", "content": current_user_content})
    return out


# ── background blocks ───────────────────────────────────────────────────────────

def render_retrieved(items: Sequence[dict[str, Any]] | None, max_tokens: int) -> str:
    """Format retrieved older turns (oldest first) within a token budget."""
    if not items or max_tokens <= 0:
        return ""
    per_item = max(60, min(300, max_tokens // 3))
    lines: list[str] = []
    used = 0
    for item in sorted(items, key=lambda x: (str(x.get("created_at") or ""), int(x.get("id") or 0))):
        content = clip_head_tail_tokens(str(item.get("content") or ""), per_item)
        if not content:
            continue
        when = str(item.get("created_at") or "")[:10]
        origin = ", other chat" if item.get("other_chat") else ""
        line = f"- [{item.get('role') or 'user'}{', ' + when if when else ''}{origin}] {content}"
        cost = estimate_tokens(line)
        if used + cost > max_tokens:
            break
        lines.append(line)
        used += cost
    return "\n".join(lines)


# ── in-turn guard ───────────────────────────────────────────────────────────────

def estimate_message_tokens(message: dict[str, Any]) -> int:
    total = 4
    content = message.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content is not None:
        total += estimate_tokens(json.dumps(content, ensure_ascii=False, default=str))
    for call in message.get("tool_calls") or []:
        fn = (call or {}).get("function") or {}
        total += estimate_tokens(str(fn.get("name") or "")) + estimate_tokens(str(fn.get("arguments") or ""))
    return total


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


@dataclass
class FitReport:
    before: int
    after: int
    compacted_tool_results: int = 0
    dropped_history_messages: int = 0


_TOOL_KEEP_TOKENS = 250
_TOOL_KEEP_NEWEST_TOKENS = 1200
_COMPACT_NOTE = "[older tool result compacted to fit the context window; re-run the tool if exact data is needed] "
_CURRENT_TURN_MARKER = "CURRENT USER MESSAGE:"


def current_turn_index(messages: Sequence[dict[str, Any]]) -> int:
    """Index of the user message that starts this turn (never dropped)."""
    fallback = 1
    for index in range(len(messages) - 1, 0, -1):
        message = messages[index]
        if message.get("role") != "user":
            continue
        fallback = fallback if fallback != 1 else index
        content = message.get("content")
        if isinstance(content, str) and _CURRENT_TURN_MARKER in content:
            return index
    return fallback


def _compact_tool(message: dict[str, Any], keep_tokens: int) -> dict[str, Any] | None:
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
    if estimate_tokens(text) <= keep_tokens:
        return None
    return {**message, "content": _COMPACT_NOTE + clip_head_tail_tokens(text, keep_tokens)}


def fit_messages_to_budget(
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    protect_tail: int = 3,
    fixed_overhead_tokens: int = 0,
) -> tuple[list[dict[str, Any]], FitReport]:
    """Shrink bulky content until the prompt fits ``max_tokens``.

    Order of sacrifice (the system prompt, the current user message, and
    tool_call/tool pairing are never removed, so the request stays valid):
      1. oldest tool results of this turn  → head+tail stubs
      2. oldest plain chat turns BEFORE the current turn → dropped
      3. last resort: the newest tool results → shortened (never emptied)
    """
    out = [dict(m) for m in messages]
    limit = max(0, int(max_tokens) - max(0, int(fixed_overhead_tokens)))
    before = estimate_messages_tokens(out)
    report = FitReport(before=before, after=before)
    if before <= limit:
        return out, report

    current = current_turn_index(out)
    protected_from = max(current + 1, len(out) - max(1, protect_tail))

    # 1) compact the oldest tool results of this turn first
    for index in range(current + 1, protected_from):
        if estimate_messages_tokens(out) <= limit:
            break
        if out[index].get("role") == "tool":
            compacted = _compact_tool(out[index], _TOOL_KEEP_TOKENS)
            if compacted is not None:
                out[index] = compacted
                report.compacted_tool_results += 1

    # 2) drop the oldest plain chat turns that precede the current user message
    index = 1
    while estimate_messages_tokens(out) > limit and index < current:
        message = out[index]
        if message.get("role") in {"user", "assistant"} and not message.get("tool_calls"):
            del out[index]
            current -= 1
            report.dropped_history_messages += 1
            continue
        index += 1
    while current > 1 and len(out) > 2 and out[1].get("role") == "assistant" and not out[1].get("tool_calls"):
        del out[1]
        current -= 1
        report.dropped_history_messages += 1

    # 3) last resort: shorten the newest tool results, oldest of them first
    for keep in (_TOOL_KEEP_NEWEST_TOKENS, _TOOL_KEEP_TOKENS):
        for index in range(max(1, current + 1), len(out)):
            if estimate_messages_tokens(out) <= limit:
                break
            if out[index].get("role") == "tool":
                compacted = _compact_tool(out[index], keep)
                if compacted is not None:
                    out[index] = compacted
                    report.compacted_tool_results += 1

    report.after = estimate_messages_tokens(out)
    if report.compacted_tool_results or report.dropped_history_messages:
        logger.info(
            "context_inturn_compacted before=%d after=%d limit=%d tool_results=%d history=%d",
            report.before, report.after, limit, report.compacted_tool_results, report.dropped_history_messages,
        )
    if report.after > limit:
        logger.error(
            "context_inturn_rejected after=%d limit=%d fixed_overhead=%d",
            report.after, limit, max(0, int(fixed_overhead_tokens)),
        )
        raise PromptBudgetExceeded(report.after, limit)
    return out, report
