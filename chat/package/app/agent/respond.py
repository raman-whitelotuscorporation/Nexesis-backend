"""Respond step: the tool-less model writes the answer from the evidence packet.

The LangGraph node is registered under the name ``llm`` so the SSE layer keeps
streaming tokens only from that node.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from package.app.agent.envelopes import SourceType
from package.app.agent.evidence import clean_citations, evidence_packet, sanitize_verifier_text, verify_grounded_answer
from package.app.agent.history_context import build_conversation_context
from package.app.agent.ledger_digest import chain_items
from package.app.agent.llm_factory import get_respond_llm
from package.app.agent.memory import save_memory
from package.app.agent.observability import log_event, now
from package.app.agent.prompts import RESPOND_SYSTEM_PROMPT
from package.app.agent.state import AgentState
from package.app.agent.trust import structured_untrusted_block
from package.app.settings import settings

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_EVIDENCE_PER_ENVELOPE = 6000
_FAILED = "I wasn't able to put an answer together from the results. Please try again."


def strip_think(text: str) -> str:
    """Remove model reasoning that leaked into visible content (model output, not user text)."""
    cleaned = _THINK_BLOCK.sub("", str(text or ""))
    return _THINK_OPEN.sub("", cleaned).strip()


def sanitize_response_text(text: str) -> str:
    """Remove planner-only envelopes and labels from customer-facing prose."""
    cleaned = strip_think(text)
    candidate = cleaned.strip()
    # Some OpenAI-compatible routes return the planner's structured envelope
    # verbatim instead of natural-language prose. Unwrap only this known internal
    # shape; arbitrary JSON requested by a user must remain untouched.
    json_candidate = candidate
    if json_candidate.startswith("```"):
        json_candidate = re.sub(r"^```(?:json)?\s*", "", json_candidate, flags=re.I)
        json_candidate = re.sub(r"\s*```$", "", json_candidate)
    try:
        payload = json.loads(json_candidate)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("response_brief"), str):
        allowed_keys = {"response_brief", "sources", "citations"}
        if set(payload).issubset(allowed_keys):
            cleaned = payload["response_brief"].strip()
    # Models may also echo the planner-only label as plain text or Markdown.
    # Strip only a leading label; do not rewrite occurrences inside user content.
    # Support both Markdown forms: **Response Brief:** and **Response Brief**:.
    cleaned = re.sub(
        r"(?im)^\s*\*\*\s*response[ _]brief\s*:\s*\*\*\s*",
        "", cleaned,
    )
    cleaned = re.sub(
        r"(?im)^\s*\*\*\s*response[ _]brief\s*\*\*\s*:\s*",
        "", cleaned,
    )
    cleaned = re.sub(r"(?im)^\s*response[ _]brief\s*:\s*", "", cleaned)
    return cleaned.strip()


def _content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            if not (isinstance(part, dict) and part.get("type") in {"thinking", "reasoning"})
        )
    return str(content or "")


def _source_label(envelope: dict[str, Any]) -> str:
    if envelope.get("source_type") == SourceType.DOCUMENT.value:
        return "Knowledge Base"
    plugin = str((envelope.get("metadata") or {}).get("plugin") or envelope.get("source_id") or "")
    try:
        from package.app.plugins.registry import plugin_registry
        found = plugin_registry.get_plugin(plugin)
        if found is not None:
            return str(found.display_name)
    except Exception:  # label lookup is cosmetic
        pass
    return plugin.replace("_", " ").title() or "Tool"


def _category(envelope: dict[str, Any]) -> str:
    meta = envelope.get("metadata") or {}
    try:
        from package.app.plugins.registry import plugin_registry
        _, tool_def = plugin_registry.find_tool_by_composite(str(meta.get("plugin") or ""), str(envelope.get("tool") or ""))
        if tool_def is not None:
            return str(tool_def.category.value).lower()
    except Exception:
        pass
    return "read"


_HISTORICAL_RESULT_FIELDS = frozenset({
    "id", "key", "event_id", "issue_key", "file_id", "message_id", "thread_id",
    "channel_id", "team_id", "calendar_id", "summary", "subject", "title", "name",
    "filename", "status", "priority", "type", "start", "end", "created", "updated",
    "modified", "date", "due", "assignee", "organizer", "mime_type", "webViewLink",
    "htmlLink", "url", "accountId", "account_id", "pos",
})


def _historical_result_evidence(memory: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Compact same-session result rows for continuity, explicitly marked historical.

    Only identifiers and descriptive metadata are included; message/document bodies,
    previews, tokens, and arbitrary provider fields are intentionally excluded.
    """
    ledger = [entry for entry in ((memory or {}).get("call_ledger") or []) if isinstance(entry, dict)]
    result: list[dict[str, Any]] = []
    for entry in reversed(ledger):
        if entry.get("superseded"):
            continue
        rows = chain_items(ledger, entry)
        safe_rows: list[dict[str, Any]] = []
        for row in rows[-8:]:
            safe: dict[str, Any] = {}
            for key, value in row.items():
                if key not in _HISTORICAL_RESULT_FIELDS or value in (None, ""):
                    continue
                if isinstance(value, dict) and key in {"start", "end"}:
                    safe[key] = {
                        str(k): str(v)[:100]
                        for k, v in value.items()
                        if k in {"date", "dateTime", "timeZone"} and v not in (None, "")
                    }
                elif isinstance(value, (str, int, float, bool)):
                    safe[key] = value if not isinstance(value, str) else value[:240]
            if safe:
                safe_rows.append(safe)
        if not safe_rows and not entry.get("result_summary"):
            continue
        plugin = str(entry.get("plugin") or "")
        result.append({
            "source": plugin.replace("_", " ").title() or "Connected service",
            "tool_id": str(entry.get("tool_id") or ""),
            "status": "historical",
            "retrieved_at": str(entry.get("updated_at") or "")[:40],
            "turn_id": entry.get("turn_id"),
            "resource_types": list(entry.get("entity_types") or []),
            "returned_item_count": len(safe_rows),
            "items": safe_rows,
            "note": "Earlier result from this conversation. It can identify a resource, but does not prove its current state or a new change.",
        })
        if len(result) >= 4:
            break
    return result


def build_evidence(state: AgentState) -> tuple[str, list[dict[str, Any]], str]:
    """Return (evidence JSON text, document citations, document evidence text)."""
    items: list[dict[str, Any]] = []
    rows = [r for r in (state.get("evidence") or []) if isinstance(r, dict)]
    doc_text, citations = evidence_packet(rows) if rows else ("", [])
    doc_added = False
    for envelope in state.get("envelopes") or []:
        if not isinstance(envelope, dict):
            continue
        status = str(envelope.get("status") or "")
        data = envelope.get("data")
        entry: dict[str, Any] = {"source": _source_label(envelope), "kind": _category(envelope)}
        display_text = str(envelope.get("display_text") or "").strip()
        if display_text:
            entry["display_text"] = display_text[:1600]
        if status == "confirmation_required":
            params = data.get("params") if isinstance(data, dict) else {}
            entry.update({
                "status": "awaiting_user_confirmation",
                "target": (data or {}).get("target") if isinstance(data, dict) else "",
                "content": params,
            })
        elif status == "unknown" and envelope.get("_execution_outcome") == "in_progress":
            entry.update({
                "status": "in_progress",
                "note": "Another request is currently processing this approved action. This request did not start a duplicate provider call. Do not claim completion; use a READ capability to reconcile after the active operation settles.",
            })
        elif status == "unknown":
            entry.update({
                "status": "outcome_unknown",
                "note": "The provider outcome could not be established. The operation may have completed. Do not claim success or failure, and do not recommend blindly retrying the write. If possible, reconcile with a read-only lookup.",
            })
        elif status == "error":
            entry.update({"status": "failed", "note": "The operation failed or was refused; do not claim it happened."})
        elif envelope.get("source_type") == SourceType.DOCUMENT.value and isinstance(data, dict) and "rows" in data:
            if not doc_added:
                entry.update({"status": "ok" if rows else "empty", "passages": doc_text[:settings.MAX_EVIDENCE_CHARS]})
                doc_added = True
            else:
                continue
        else:
            text = json.dumps(data, ensure_ascii=False, default=str)
            declared_fields = envelope.get("_provenance_result_collection_fields")
            collection_fields = (
                [str(field) for field in declared_fields if isinstance(field, str) and field]
                if isinstance(declared_fields, list) and declared_fields
                else ["items", "rows", "results"]
            )
            returned_count: int | None = None
            for field in collection_fields:
                collection = data.get(field) if isinstance(data, dict) else None
                if isinstance(collection, list):
                    returned_count = len(collection)
                    break
            empty = returned_count == 0
            entry.update({
                "status": "empty" if empty else ("partial" if status == "partial" else "ok"),
                "result": text[:_EVIDENCE_PER_ENVELOPE],
            })
            if returned_count is not None:
                entry["returned_item_count"] = returned_count
            if isinstance(data, dict):
                for total_field in ("total_known", "total_count", "total"):
                    total_value = data.get(total_field)
                    if isinstance(total_value, int) and not isinstance(total_value, bool) and total_value >= 0:
                        entry["reported_total"] = total_value
                        break
                for more_field in ("has_more", "truncated"):
                    if isinstance(data.get(more_field), bool):
                        entry["has_more"] = data[more_field]
                        break
                if data.get("next_page_token"):
                    entry["has_more"] = True
            if len(text) > _EVIDENCE_PER_ENVELOPE:
                entry["note"] = "Result shortened; do not claim it is exhaustive."
        items.append(entry)
    current_turn_tool_count = len(items)
    historical_items = _historical_result_evidence(state.get("memory"))
    items.extend(historical_items)
    for action in state.get("inflight_actions") or []:
        if not isinstance(action, dict):
            continue
        status = str(action.get("status") or "").casefold()
        if status not in {"executing", "unknown", "expired"}:
            continue
        tool_id = str(action.get("tool_id") or "")
        plugin = tool_id.partition(".")[0]
        source_name = _source_label({"metadata": {"plugin": plugin}})
        if status == "expired":
            items.append({
                "source": source_name,
                "kind": "action",
                "status": "expired",
                "note": "The approved or pending action expired before provider execution. It was not executed. A new approval is required if the user still wants this change.",
            })
        elif status == "executing":
            items.append({
                "source": source_name,
                "kind": "action",
                "status": "in_progress",
                "note": "A previously approved operation is recorded as executing. Its completion has not been established. Do not claim success or failure.",
            })
        else:
            items.append({
                "source": source_name,
                "kind": "action",
                "status": "outcome_unknown",
                "note": "A previously approved operation has an unknown provider outcome. Do not claim success or failure and do not repeat the write. Reconcile through an appropriate read if possible.",
            })
    for action in state.get("approved_actions") or []:
        if not isinstance(action, dict):
            continue
        if str(action.get("status") or "").casefold() != "approved":
            continue
        items.append({
            "source": _source_label({"metadata": {"plugin": str(action.get("tool_id") or "").partition(".")[0]}}),
            "kind": "action",
            "status": "approved_not_executed",
            "action_id": str(action.get("action_id") or ""),
            "tool_id": str(action.get("tool_id") or ""),
            "note": "The user approved this exact action, but no provider execution is recorded in this turn. Do not claim it was completed. The agent may decide whether to execute it in a later reasoning step.",
        })

    packet: dict[str, Any] = {"results": items}
    if state.get("limit_notice"):
        packet["limits"] = str(state["limit_notice"])
    if not items:
        packet["note"] = "No current-turn tool result or saved historical result is available."
    elif current_turn_tool_count == 0 and historical_items:
        packet["note"] = (
            "No provider call was made in this turn. Historical results from this same session are attached "
            "for reference resolution only; they do not establish current provider state."
        )
    return json.dumps(packet, ensure_ascii=False), citations, doc_text


def _finish_reason(chunk: Any) -> str:
    """Read common LangChain/LiteLLM finish-reason metadata shapes."""
    for attribute in ("response_metadata", "generation_info", "additional_kwargs"):
        metadata = getattr(chunk, attribute, None)
        if not isinstance(metadata, dict):
            continue
        reason = metadata.get("finish_reason") or metadata.get("stop_reason")
        if reason:
            return str(reason).strip().casefold()
        choices = metadata.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            if reason:
                return str(reason).strip().casefold()
    return ""


async def _stream_response(
    model: Any, messages: list[Any], parts: list[str] | None = None, *, label: str = "",
) -> tuple[str, str]:
    """Stream one answer. ``parts`` (optional) lets the caller see whether any text
    was produced before a failure; usage is logged when the provider reports it."""
    import time as _time

    from package.app.agent.llm_usage import record_llm_usage

    parts = parts if parts is not None else []
    finish_reason = ""
    usage: Any = None
    started = _time.perf_counter()
    async for chunk in model.astream(messages):
        content = _content_to_str(getattr(chunk, "content", ""))
        if content:
            parts.append(content)
        observed_reason = _finish_reason(chunk)
        if observed_reason:
            finish_reason = observed_reason
        chunk_usage = getattr(chunk, "usage_metadata", None)
        if chunk_usage:
            usage = chunk_usage
    record_llm_usage(
        "respond", label or str(settings.MODEL_NAME), usage,
        latency_ms=int((_time.perf_counter() - started) * 1000),
    )
    return "".join(parts), finish_reason


async def _generate(messages: list[Any]) -> str:
    """Stream the answer and retry once with a larger budget when it is truncated.

    If the primary answer model fails BEFORE it produced any text and
    ``RESPOND_FALLBACK_MODEL`` is set, the answer is generated once with that model
    (a failure after text was streamed is not retried, so the user never sees
    duplicated output).
    """
    produced: list[str] = []
    fallback_used = ""
    try:
        text, finish_reason = await _stream_response(get_respond_llm(), messages, produced)
    except Exception as exc:
        fallback_model = str(settings.RESPOND_FALLBACK_MODEL or "").strip()
        if produced or not fallback_model or fallback_model == str(settings.MODEL_NAME):
            raise
        logger.warning(
            "respond_model_fallback primary_error=%s fallback=%s", type(exc).__name__, fallback_model,
        )
        from package.app.agent.llm_factory import make_llm
        fallback_used = fallback_model
        text, finish_reason = await _stream_response(
            make_llm(fallback_model).bind(temperature=settings.RESPOND_TEMPERATURE), messages,
            label=fallback_model,
        )
    length_reasons = {"length", "max_tokens", "token_limit", "max_output_tokens"}
    if finish_reason not in length_reasons:
        return text

    base_budget = max(1, int(settings.MAX_TOKENS))
    from package.app.agent.context_budget import respond_context_window
    context_cap = max(1, respond_context_window() - 1024)
    retry_budget = min(max(base_budget + 1, int(settings.LLM_LENGTH_RETRY_MAX_TOKENS)), context_cap)
    if retry_budget <= base_budget:
        logger.warning("respond_output_truncated retry_skipped base_tokens=%d", base_budget)
        return text.rstrip() + "\n\n_The response may be incomplete because it reached the configured output limit._"

    logger.warning(
        "respond_output_truncated retrying base_tokens=%d retry_tokens=%d",
        base_budget, retry_budget,
    )
    if fallback_used:
        from package.app.agent.llm_factory import make_llm
        retry_model = make_llm(fallback_used).bind(temperature=settings.RESPOND_TEMPERATURE, max_tokens=retry_budget)
    else:
        retry_model = get_respond_llm().bind(max_tokens=retry_budget)
    retried_text, retry_reason = await _stream_response(retry_model, messages)
    if retry_reason in length_reasons:
        logger.warning("respond_output_truncated_after_retry retry_tokens=%d", retry_budget)
        return retried_text.rstrip() + "\n\n_The response may be incomplete because it reached the configured output limit._"
    return retried_text or text


def _ensure_targets_shown(text: str, awaiting: list[dict[str, Any]]) -> str:
    """A confirmation prompt must always name the item it acts on, whatever the model wrote.

    The label comes from a prior read result (title, subject or name), so appending it needs
    no language of its own. A model failure still yields a prompt that names each target.
    """
    labels = [str(a.get("target") or "").strip() for a in awaiting if isinstance(a, dict)]
    missing = [label for label in dict.fromkeys(labels) if label and label.casefold() not in text.casefold()]
    if not awaiting:
        return text
    if text == _FAILED:
        text = "Confirmation needed before anything is changed. Reply to confirm or cancel."
    if missing:
        text = text.rstrip() + "\n\n" + "\n".join(f"\u2022 {label}" for label in missing)
    return text


async def llm_node(state: AgentState) -> dict[str, Any]:
    """Write the final answer; never raises."""
    started = now()
    try:
        update = await _respond(state)
    except Exception:
        logger.exception("respond step failed")
        update = {"messages": [AIMessage(content=_FAILED)]}
    update["generation_time"] = now() - started
    merged = {**state, **update}
    try:
        log_event(
            str(state.get("trace_id") or "unknown"), "completed", intent=merged.get("intent"),
            sources=merged.get("sources"), stop=merged.get("loop_stop_reason"),
            chunks=len(merged.get("evidence") or []),
        )
        await save_memory(str(state.get("session_id") or ""), merged)
    except Exception as exc:  # memory persistence is best-effort
        logger.warning("save_memory failed session=%s error_type=%s message=%s", state.get("session_id"), type(exc).__name__, str(exc)[:200])
    return update


def _fallback_from_current_results(state: AgentState) -> str:
    """Produce a factual answer from current tool envelopes if the answer model fails."""
    lines: list[str] = []
    awaiting = [row for row in (state.get("awaiting_confirmation") or []) if isinstance(row, dict)]
    if awaiting:
        summaries = list(dict.fromkeys(
            str(row.get("summary") or row.get("target") or "The requested change").strip()
            for row in awaiting
        ))
        if len(summaries) == 1:
            lines.append(
                "Ready when you are. This has NOT been executed yet:\n"
                f"• {summaries[0]}\n\n"
                "Reply **Confirm** to execute this exact action, or **Cancel** to drop it."
            )
        else:
            lines.append(
                f"I prepared {len(summaries)} changes. They have NOT been executed yet:\n"
                + "\n".join(f"• {summary}" for summary in summaries)
                + "\n\nReply **confirm all** to run them in order, or tell me which one to approve."
            )
    for action in state.get("approved_actions") or []:
        if isinstance(action, dict) and str(action.get("status") or "").casefold() == "approved":
            lines.append("The action was approved but provider execution is not recorded; it is NOT confirmed complete.")
    for action in state.get("inflight_actions") or []:
        if isinstance(action, dict) and str(action.get("status") or "").casefold() in {"executing", "unknown", "expired"}:
            lines.append("The action is still processing or its provider outcome is unverified. It is NOT confirmed complete.")
    for envelope in state.get("envelopes") or []:
        if not isinstance(envelope, dict):
            continue
        status = str(envelope.get("status") or "").casefold()
        source = _source_label(envelope)
        display = str(envelope.get("display_text") or "").strip()
        if status in {"success", "partial"}:
            if display:
                lines.append(f"{source}: {display[:1400]}")
        elif status in {"error", "not_connected", "capability_not_available", "timeout", "rate_limited"}:
            safe_message = str(envelope.get("user_message") or envelope.get("error") or display).strip()
            lines.append(f"{source}: {safe_message[:500] or 'The operation could not be completed.'}")
        elif status == "unknown":
            lines.append(f"{source}: The provider outcome is not yet known. I will not repeat the operation automatically.")
    if lines:
        return "\n\n".join(lines)
    return sanitize_response_text(str(state.get("response_brief") or ""))


_WRITE_OFFER_RE = re.compile(
    r"(?:would you like me to|do you want me to|shall i|should i|(?:please )?(?:reply )?confirm)"
    r"[^?\n]{0,80}?\b(?:post|send|create|add|update|delete|execute)\b|not been executed",
    re.IGNORECASE,
)
_YES = {"yes", "yes please", "yeah", "yep", "yup", "sure", "confirm", "confirmed", "approve",
        "approved", "proceed", "please proceed", "go ahead", "do it", "execute", "ok", "okay",
        "confirm all", "approve all", "confirm both", "yes confirm", "confirm it", "yes send it", "send it"}


def _unbacked_confirmation(state: AgentState) -> bool:
    """True when the user said yes to a write offer (messages: offer, then yes)."""
    turns = [
        (str(getattr(m, "type", "")), str(getattr(m, "content", "")))
        for m in state.get("messages") or []
    ]
    if len(turns) < 2 or turns[-1][0] != "human" or turns[-2][0] != "ai":
        return False
    reply = re.sub(r"[^a-z]+", " ", turns[-1][1].casefold()).strip()
    return reply in _YES and bool(_WRITE_OFFER_RE.search(turns[-2][1]))


def _mutation_safety_response(state: AgentState) -> str | None:
    """Return a deterministic non-success response when no verified write exists.

    The response LLM is intentionally bypassed for pending, failed, partial or
    uncertain mutations. This both prevents unsupported success claims and saves
    a second model request on precisely the turns where the execution state is
    already known by the runtime.
    """
    envelopes = [row for row in (state.get("envelopes") or []) if isinstance(row, dict)]
    write_rows = [
        row for row in envelopes
        if str(row.get("_provenance_category") or "").upper() in {"WRITE", "DESTRUCTIVE"}
    ]
    awaiting = state.get("awaiting_confirmation") or []
    approved = [
        row for row in (state.get("approved_actions") or [])
        if isinstance(row, dict) and str(row.get("status") or "").casefold() == "approved"
    ]
    inflight = [
        row for row in (state.get("inflight_actions") or [])
        if isinstance(row, dict) and str(row.get("status") or "").casefold() in {"executing", "unknown", "expired"}
    ]

    if not (write_rows or awaiting or approved or inflight) and _unbacked_confirmation(state):
        return (
            "Nothing was executed. I could not match your reply to a prepared action. "
            "Please tell me again what to change, and I will prepare it for your confirmation."
        )

    # Even if request-intent metadata was incomplete, a current-turn write
    # lifecycle state must never be handed to the answer model for interpretation.
    if not state.get("requested_mutation") and not (write_rows or awaiting or approved or inflight):
        return None

    if awaiting or approved or inflight:
        details = _fallback_from_current_results({**state, "response_brief": ""})
        return details or (
            "The requested change has NOT been completed. It is pending confirmation or execution; "
            "no successful provider result is recorded."
        )

    unsuccessful = [
        row for row in write_rows
        if str(row.get("status") or "").casefold() != "success"
        or str(row.get("_execution_outcome") or "").casefold() != "succeeded"
    ]
    if unsuccessful:
        details = _fallback_from_current_results({**state, "response_brief": ""})
        statuses = {str(row.get("status") or "").casefold() for row in unsuccessful}
        if "unknown" in statuses:
            prefix = "The requested change is NOT confirmed complete because the provider outcome is unknown."
        elif "partial" in statuses:
            prefix = "The requested change was only partially completed; it is NOT fully complete."
        else:
            prefix = "The requested change did NOT complete successfully."
        return prefix + ("\n\n" + details if details else "")

    return None


async def _respond(state: AgentState) -> dict[str, Any]:
    if state.get("direct_response") and str(state.get("tool_output") or "").strip():
        return {"messages": [AIMessage(content=sanitize_verifier_text(str(state["tool_output"])))]}
    if state.get("selection_payload"):
        return {"messages": [AIMessage(content=str(state["selection_payload"]))]}

    guarded_response = _mutation_safety_response(state)
    if guarded_response:
        text = sanitize_verifier_text(guarded_response)
        return {"messages": [AIMessage(content=text)], "tool_output": text, "citations": [], "verification": {}}

    packet, citations, doc_text = build_evidence(state)
    from package.app.agent.context_budget import (
        attach_current_turn, select_history_window, fit_messages_to_budget,
        input_budget_tokens, PromptBudgetExceeded, respond_context_window,
    )
    from package.app.agent.context_pack import assemble_context_pack
    from package.app.agent.history_context import retrieved_block, summary_system_section, user_memory_block
    from package.app.agent.token_estimate import estimate_tokens

    pack = state.get("context_pack")
    if pack is None:
        pack = assemble_context_pack(state.get("messages") or [], state.get("rolling_summary"))
    execution_note = ""
    if not any(
        str(row.get("_provenance_category") or "").upper() in {"WRITE", "DESTRUCTIVE"}
        for row in state.get("envelopes") or [] if isinstance(row, dict)
    ):
        # Intent detection is heuristic, so the answer model still writes the reply
        # (it may be a clarifying question or a draft) but is told what really ran.
        execution_note = (
            "Execution status: no change was made in any connected service during this turn. "
            "Do not say or imply that anything was created, sent, updated or deleted during this turn.\n\n"
        )
    evidence_block = (
        "Evidence packet:\n"
        + structured_untrusted_block("evidence", packet, max_chars=settings.MAX_EVIDENCE_CHARS + 6000)
    )
    # The answer step gets the same chat-native history as the planner, minus
    # whatever room the evidence packet needs.
    respond_window = respond_context_window()
    retry_completion_reserve = min(
        max(int(settings.MAX_TOKENS), int(settings.LLM_LENGTH_RETRY_MAX_TOKENS)),
        max(1, respond_window - 1024),
    )
    # History for the answer is bounded by BOTH the configured history budget (the same one the
    # planner used) and this model's real input room, so it never exceeds what the planner saw.
    hard_input = input_budget_tokens(
        window=respond_window, completion_tokens=retry_completion_reserve,
        fraction=settings.CONTEXT_INPUT_FRACTION,
        safety_tokens=max(256, int(settings.CONTEXT_OVERHEAD_TOKENS)),
    )
    respond_budget = max(
        0,
        min(hard_input, int(pack.budget_tokens))
        - pack.summary_tokens - pack.retrieved_tokens - estimate_tokens(evidence_block),
    )
    from package.app.agent.context_pack import _window_anchor
    window = select_history_window(
        state.get("messages") or [], budget_tokens=respond_budget,
        min_message_id=_window_anchor(getattr(pack, "summary_cursor", 0)),
    )
    human = (
        (retrieved_block(pack.retrieved_text) + "\n\n" if pack.retrieved_text else "")
        + (user_memory_block(str(state.get("user_memory_text") or "")) + "\n\n" if state.get("user_memory_text") else "")
        + f"CURRENT USER MESSAGE:\nUser question:\n{state.get('original_question') or ''}\n\n"
        f"Response brief from the planning step (guidance only, may be empty):\n{state.get('response_brief') or '(none)'}\n\n"
        + execution_note
        + evidence_block
    )
    messages = [
        SystemMessage(content=RESPOND_SYSTEM_PROMPT + summary_system_section(pack.summary_text)),
        *[
            (AIMessage if item["role"] == "assistant" else HumanMessage)(content=item["content"])
            for item in attach_current_turn(window.messages, human)
        ],
    ]
    try:
        provider_messages = [
            {"role": "system" if isinstance(item, SystemMessage) else "assistant" if isinstance(item, AIMessage) else "user",
             "content": _content_to_str(item.content)}
            for item in messages
        ]
        try:
            provider_messages, _fit = fit_messages_to_budget(
                provider_messages,
                input_budget_tokens(
                    window=respond_window, completion_tokens=retry_completion_reserve,
                    fraction=settings.CONTEXT_INTURN_MAX_FRACTION,
                    safety_tokens=256,
                ),
            )
        except PromptBudgetExceeded as exc:
            logger.warning(
                "respond_prompt_rejected session=%s estimated=%d available=%d",
                state.get("session_id"), exc.estimated_tokens, exc.available_tokens,
            )
            raise
        messages = [
            SystemMessage(content=item["content"]) if item["role"] == "system"
            else AIMessage(content=item["content"]) if item["role"] == "assistant"
            else HumanMessage(content=item["content"])
            for item in provider_messages
        ]
        text = sanitize_response_text(await _generate(messages))
    except Exception as exc:
        logger.warning(
            "respond_model_unavailable_using_evidence_fallback error_type=%s",
            type(exc).__name__,
        )
        text = sanitize_response_text(_fallback_from_current_results(state))
    if not text:
        text = sanitize_response_text(_fallback_from_current_results(state)) or _FAILED

    verification: dict[str, Any] = {}
    if settings.ANSWER_VERIFICATION_ENABLED and doc_text and text != _FAILED:
        verification = await verify_grounded_answer(text, doc_text)
        if verification.get("verdict") == "fail" and str(verification.get("answer") or "").strip():
            text = str(verification["answer"]).strip()
    text = sanitize_verifier_text(clean_citations(text, citations)) if citations else sanitize_verifier_text(text)
    text = _ensure_targets_shown(text, state.get("awaiting_confirmation") or [])
    return {
        "messages": [AIMessage(content=text)], "tool_output": text,
        "citations": citations, "verification": verification,
    }
