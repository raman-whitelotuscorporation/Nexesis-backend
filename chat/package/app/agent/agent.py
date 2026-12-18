"""
Public agent interface — the only file chat_handlers.py imports.

Exposes:
    stream_agent_response()   async generator yielding text tokens
    warmup()                  pre-load model on service startup
"""
from __future__ import annotations
import asyncio
import json
import logging
import re
import time
from typing import AsyncGenerator, Any
from langchain_core.messages import HumanMessage, AIMessage

from package.app.agent.graph import get_graph
from package.app.agent.llm_factory import get_llm
from package.app.agent.memory import load_memory
from package.app.agent.observability import new_trace_id
from package.app.agent.state import AgentState
from package.app.settings import settings

logger = logging.getLogger(__name__)

async def _load_pending_actions(tenant_id: str, user_id: str, session_id: str) -> list[dict]:
    """Load pending approvals from the durable, tenant-scoped action store."""
    if not (tenant_id and user_id and session_id):
        return []
    try:
        from package.app.agent.confirmation_engine import PendingActionStore
        store = PendingActionStore(None, settings.CONFIRMATION_TTL_SECONDS)
        actions = await store.list_pending(
            tenant_id=tenant_id, user_id=user_id, session_id=session_id,
        )
        return [action.to_dict() for action in actions]
    except Exception as exc:
        # Missing/unavailable approval state must never make a write permissive.
        logger.warning("pending_actions_load_failed error_type=%s", type(exc).__name__)
        return []


async def _load_approved_actions(tenant_id: str, user_id: str, session_id: str) -> list[dict]:
    """Load actions approved in an earlier turn but not yet dispatched."""
    if not (tenant_id and user_id and session_id):
        return []
    try:
        from package.app.agent.confirmation_engine import PendingActionStore
        store = PendingActionStore(None, settings.CONFIRMATION_TTL_SECONDS)
        actions = await store.list_actions(
            tenant_id=tenant_id, user_id=user_id, session_id=session_id,
            statuses={"approved"},
        )
        return [action.to_dict() for action in actions]
    except Exception as exc:
        logger.warning("approved_actions_load_failed error_type=%s", type(exc).__name__)
        return []


async def _load_inflight_actions(tenant_id: str, user_id: str, session_id: str) -> list[dict]:
    """Load executing, uncertain and expired actions for continuity; none are executable controls."""
    if not (tenant_id and user_id and session_id):
        return []
    try:
        from package.app.agent.confirmation_engine import PendingActionStore
        store = PendingActionStore(None, settings.CONFIRMATION_TTL_SECONDS)
        actions = await store.list_actions(
            tenant_id=tenant_id, user_id=user_id, session_id=session_id,
            statuses={"executing", "unknown", "expired"},
        )
        return [action.to_dict() for action in actions]
    except Exception as exc:
        logger.warning("inflight_actions_load_failed error_type=%s", type(exc).__name__)
        return []


def _llm_error_message(e: Exception) -> str:
    """
    Map LLM API exceptions to user-friendly messages.
    Covers all known OpenRouter / OpenAI error types.
    """
    err = str(e).lower()
    code = getattr(getattr(e, "response", None), "status_code", None)
    # Extract numeric code from error string as fallback
    if code is None:
        m = re.search(r"error code[:\s]+(\d+)", err)
        code = int(m.group(1)) if m else None

    # 429 — daily free limit exhausted
    if code == 429 or "rate limit" in err or "free-models-per-day" in err:
        if "free-models-per-day" in err or "daily" in err:
            return (
                "⚠️ The AI model's **daily free limit has been reached**. "
                "Please try again tomorrow, or ask the administrator to add credits to the OpenRouter account."
            )
        # per-minute rate limit
        return (
            "⚠️ Too many requests in a short time. "
            "Please wait a moment and try again."
        )

    # 401 — invalid or missing API key
    if code == 401 or "invalid api key" in err or "unauthorized" in err or "authentication" in err:
        return (
            "⚠️ The AI service could not authenticate. "
            "Please check that a valid **LLM_API_KEY** is set in the server configuration."
        )

    # 402 — insufficient credits
    if code == 402 or "insufficient" in err or "credits" in err or "billing" in err:
        return (
            "⚠️ The AI account has **insufficient credits**. "
            "Please add credits at openrouter.ai to continue."
        )

    # 503 / 502 — provider down or overloaded
    if code in (502, 503) or "service unavailable" in err or "overloaded" in err or "bad gateway" in err:
        return (
            "⚠️ The AI provider is temporarily unavailable. "
            "Please try again in a few minutes."
        )

    # Connection / network error
    if "connection" in err or "network" in err or "unreachable" in err or "connect timeout" in err:
        return (
            "⚠️ Could not reach the AI service. "
            "Please check your internet connection and try again."
        )

    # Timeout
    if "timeout" in err or "timed out" in err or "read timeout" in err:
        return (
            "⚠️ The AI took too long to respond. "
            "Please try again — shorter messages tend to respond faster."
        )

    # Context length / token limit exceeded
    if ("context" in err or "token" in err) and ("limit" in err or "exceed" in err or "length" in err):
        return (
            "⚠️ Your message or conversation is too long for the AI model. "
            "Please start a new chat or shorten your message."
        )

    # 404 — model not found
    if code == 404 or "model not found" in err or "no endpoints" in err:
        return (
            "⚠️ The configured AI model is not available. "
            "Please check the **MODEL_NAME** setting in the server configuration."
        )

    # Generic fallback
    return "⚠️ Something went wrong with the AI service. Please try again."


AgentStreamEvent = dict[str, Any]


def _event(event_type: str, **data: Any) -> AgentStreamEvent:
    return {"type": event_type, "data": data}


# ── Activity event helpers ────────────────────────────────────────────────────
# User-visible labels for each tool/node. Never expose internal function names.
_TOOL_LABELS: dict[str, str] = {
    # RAG tools
    "search_knowledge_base":    "Searching uploaded documents",
    "read_document_text":       "Reading document content",
    "find_documents_mentioning": "Searching documents",
    "list_knowledge_documents": "Listing available documents",
    "document_operation":       "Reviewing matching documents",
    "list_documents":           "Listing available documents",
    "request_document_selection": "Preparing document choices",
    # Builtin tools
    "calculate":                "Calculating",
    "get_current_datetime":     "Checking current time",
    "document_mutation_request": "Preparing document action",
    "capability_not_available": "Checking capabilities",
}

_PLUGIN_LABELS: dict[str, str] = {
    "email":        "Retrieving relevant Gmail correspondence",
    "gmail":        "Retrieving relevant Gmail correspondence",
    "google_drive": "Searching Google Drive",
    "jira":         "Searching Jira for relevant issues",
    "slack":        "Searching Slack discussions",
    "google_cal":   "Checking upcoming Calendar events",
    "teams":        "Searching Microsoft Teams",
}

_SOURCE_TYPE_MAP: dict[str, str] = {
    "email":        "gmail",
    "gmail":        "gmail",
    "google_drive": "google_drive",
    "jira":         "jira",
    "slack":        "slack",
    "google_cal":   "google_cal",
    "teams":        "teams",
    "knowledge_base": "document",
}

_PLUGIN_DISPLAY_NAMES: dict[str, str] = {
    "email":        "Gmail",
    "gmail":        "Gmail",
    "google_drive": "Google Drive",
    "jira":         "Jira",
    "slack":        "Slack",
    "google_cal":   "Google Calendar",
    "teams":        "Microsoft Teams",
}

# Static home URLs for each plugin. Jira is omitted here because its origin
# is derived at runtime from the result payload (see _plugin_home_url).
_PLUGIN_HOME_URLS: dict[str, str] = {
    "email":        "https://mail.google.com/mail/u/0/#inbox",
    "gmail":        "https://mail.google.com/mail/u/0/#inbox",
    "google_drive": "https://drive.google.com/drive/my-drive",
    "google_cal":   "https://calendar.google.com/calendar/u/0/r",
    "slack":        "https://app.slack.com/client",
    "teams":        "https://teams.microsoft.com",
}

_JIRA_FALLBACK_URL = "https://start.atlassian.com"


def _plugin_home_url(plugin: str, data_payload: Any) -> str | None:
    """Return the home URL for a plugin chip.

    For Jira, extract scheme+host from the first item url in the result payload
    (built by jira_client as "<site>/browse/<KEY>"). Falls back to the Atlassian
    start page when no item url is available. For all other plugins, returns the
    static entry from _PLUGIN_HOME_URLS, or None for unknown plugins.
    Only http/https URLs are returned; tokens and IDs are never included.
    """
    if plugin == "jira":
        items = data_payload.get("items") if isinstance(data_payload, dict) else None
        if isinstance(items, list):
            for item in items:
                raw = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
                if raw.startswith(("http://", "https://")):
                    from urllib.parse import urlparse
                    parsed = urlparse(raw)
                    if parsed.scheme in ("http", "https") and parsed.netloc:
                        return f"{parsed.scheme}://{parsed.netloc}"
        return _JIRA_FALLBACK_URL
    return _PLUGIN_HOME_URLS.get(plugin)


def _activity_label(tool_name: str, plugin: str) -> str:
    """Return a user-visible description for a tool step."""
    if plugin:
        return _PLUGIN_LABELS.get(plugin, f"Searching {plugin}")
    return _TOOL_LABELS.get(tool_name, "Processing")


def _activity_event(
    step_id: str,
    tool_name: str,
    plugin: str,
    status: str,
    duration_ms: int | None = None,
    error: str | None = None,
) -> AgentStreamEvent:
    data: dict[str, Any] = {
        "step_id":   step_id,
        "label":     _activity_label(tool_name, plugin),
        "status":    status,
        "tool_name": tool_name,
        "category":  "plugin" if plugin else "retrieval" if "knowledge" in tool_name or "document" in tool_name else "builtin",
    }
    if duration_ms is not None:
        data["duration_ms"] = duration_ms
    if error:
        data["error"] = error
    return {"type": "activity", "data": data}


def _source_events_from_envelopes(
    envelopes: list[dict[str, Any]],
    citations: list[dict[str, Any]] | None = None,
) -> list[AgentStreamEvent]:
    """Extract source_discovered events from completed tool envelopes.

    Only emits sources for successful/partial results. Never fabricates metadata.
    citations: accumulated state citations used to map doc_id → label (S1/D1 etc.).
    """
    events: list[AgentStreamEvent] = []
    seen: set[str] = set()

    for env in envelopes:
        status = str(env.get("status") or "")
        if status not in ("success", "partial"):
            continue

        source_type_raw = str(env.get("source_type") or "")
        metadata = env.get("metadata") or {}
        plugin = str(metadata.get("plugin") or "")
        tool = str(env.get("tool") or "")
        source_id = str(env.get("source_id") or "")

        if tool == "capability_not_available":
            continue

        # Build doc_id → citation label map from accumulated citations
        _doc_id_to_label: dict[str, str] = {}
        for cit in (citations or []):
            if isinstance(cit, dict):
                cit_doc_id = str(cit.get("doc_id") or "")
                cit_label = str(cit.get("citation_id") or cit.get("id") or "")
                if cit_doc_id and cit_label:
                    _doc_id_to_label[cit_doc_id] = cit_label

        # Document sources — emit one source per unique doc_id
        if source_type_raw == "DOCUMENT":
            doc_ids = metadata.get("doc_ids") or []
            data_payload = env.get("data") or {}
            rows: list[dict] = []
            if isinstance(data_payload, dict):
                # Search tools return rows; catalogue/mention tools return items;
                # document_operation returns citations; read_document_text returns
                # one document_id + source pair. Preserve all these shapes so a
                # successful document read never degrades to the generic "Document".
                for collection_key in ("rows", "items", "documents", "results", "citations"):
                    collection = data_payload.get(collection_key)
                    if isinstance(collection, list):
                        rows.extend(row for row in collection if isinstance(row, dict))
                direct_doc_id = str(data_payload.get("document_id") or data_payload.get("doc_id") or "")
                if direct_doc_id:
                    rows.append({
                        "doc_id": direct_doc_id,
                        "source": (
                            data_payload.get("original_filename")
                            or data_payload.get("source")
                            or data_payload.get("title")
                        ),
                    })

            # Keep the best available display filename for metadata-only fallbacks.
            doc_titles: dict[str, str] = {}
            for row in rows:
                doc_id = str(row.get("doc_id") or row.get("document_id") or "")
                title = str(
                    row.get("original_filename") or row.get("filename")
                    or row.get("source") or row.get("title") or row.get("name") or ""
                ).strip()
                if doc_id and title:
                    doc_titles[doc_id] = title
                if not doc_id or doc_id in seen:
                    continue
                seen.add(doc_id)
                citation_id = _doc_id_to_label.get(doc_id) or doc_id
                events.append({"type": "source_discovered", "data": {
                    "source_id":   doc_id,
                    "source_type": "document",
                    "title":       title or "Document",
                    "connector":   "Knowledge Base",
                    "citation_id": citation_id,
                }})

            # Fallback: emit doc_ids from metadata when rows had no detail.
            for doc_id in doc_ids:
                doc_id = str(doc_id or "")
                if doc_id and doc_id not in seen:
                    seen.add(doc_id)
                    citation_id = _doc_id_to_label.get(doc_id) or doc_id
                    events.append({"type": "source_discovered", "data": {
                        "source_id":   doc_id,
                        "source_type": "document",
                        "title":       doc_titles.get(doc_id) or "Document",
                        "connector":   "Knowledge Base",
                        "citation_id": citation_id,
                    }})

        # Plugin sources — prefer one source per returned resource. Only fall back
        # to a connector landing page when the provider result has no stable resource
        # identifier or canonical URL to cite.
        elif source_type_raw == "PLUGIN" and plugin:
            connector = _SOURCE_TYPE_MAP.get(plugin, plugin)
            title_default = _PLUGIN_DISPLAY_NAMES.get(plugin, plugin.replace("_", " ").title())
            data_payload = env.get("data") or {}
            resource_rows: list[dict[str, Any]] = []
            if isinstance(data_payload, dict):
                for collection_key in ("items", "results", "messages", "files", "events", "issues", "records"):
                    collection = data_payload.get(collection_key)
                    if isinstance(collection, list):
                        resource_rows.extend(row for row in collection if isinstance(row, dict))
                        if resource_rows:
                            break
                if not resource_rows and any(
                    key in data_payload for key in ("id", "message_id", "file_id", "issue_key", "key", "url", "webUrl", "webViewLink", "htmlLink", "permalink")
                ):
                    resource_rows = [data_payload]

            emitted_resource = False
            for row in resource_rows:
                resource_id = ""
                for key in ("id", "message_id", "thread_id", "file_id", "driveId", "event_id", "issue_id", "issue_key", "key", "channel_id"):
                    value = row.get(key)
                    if value is not None and str(value).strip():
                        resource_id = str(value).strip()
                        break
                resource_url = ""
                for key in ("url", "webUrl", "webViewLink", "htmlLink", "permalink", "link", "href"):
                    value = row.get(key)
                    candidate = str(value or "").strip()
                    if candidate.startswith(("https://", "http://")):
                        resource_url = candidate
                        break
                if not resource_id and not resource_url:
                    continue
                identity = resource_id or resource_url
                dedup_key = f"{plugin}:{identity}"
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                resource_title = ""
                for key in ("subject", "summary", "title", "name", "filename", "displayName", "key"):
                    value = row.get(key)
                    if value is not None and str(value).strip():
                        resource_title = str(value).strip()
                        break
                chip: dict[str, Any] = {
                    "source_id": dedup_key,
                    "source_type": connector,
                    "title": resource_title or title_default,
                    "connector": plugin,
                    "citation_id": dedup_key,
                }
                if resource_url:
                    chip["url"] = resource_url
                events.append({"type": "source_discovered", "data": chip})
                emitted_resource = True

            if not emitted_resource:
                dedup_key = f"{plugin}:home"
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    chip = {
                        "source_id": dedup_key,
                        "source_type": connector,
                        "title": title_default,
                        "connector": plugin,
                        "citation_id": dedup_key,
                    }
                    home_url = _plugin_home_url(plugin, data_payload)
                    if home_url:
                        chip["url"] = home_url
                    events.append({"type": "source_discovered", "data": chip})

    return events


def _selector_event(content: str) -> AgentStreamEvent | None:
    marker = "__DOCUMENT_SELECTOR__"
    if not isinstance(content, str) or marker not in content:
        return None
    payload_text = content.split(marker, 1)[1].strip()
    try:
        parsed = json.loads(payload_text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    prompt = "Which document would you like me to continue with?"
    operation = "document_summary"
    action_label = "Continue"
    multi_select = False
    min_selection = 1
    if isinstance(parsed, dict):
        documents = parsed.get("documents")
        prompt = str(parsed.get("prompt") or prompt)
        operation = str(parsed.get("operation") or operation)
        action_label = str(parsed.get("action_label") or action_label)
        is_compare = operation in {"document_comparison", "compare"} or action_label.casefold().startswith("compare")
        if is_compare:
            operation = "document_comparison"
            action_label = "Compare"
            multi_select = True
        else:
            multi_select = bool(parsed.get("multi_select"))
        try:
            min_selection = max(2 if is_compare else 1, int(parsed.get("min_selection") or (2 if is_compare else 1)))
        except (TypeError, ValueError):
            min_selection = 2 if is_compare else 1
        if is_compare and not prompt:
            prompt = "Sure — which documents would you like me to compare? Select at least two documents."
    else:
        documents = parsed
        min_selection = 1
    if not isinstance(documents, list):
        return None
    documents = [d for d in documents if isinstance(d, dict) and d.get("doc_id")]
    if not documents:
        return None
    return _event(
        "document_selector",
        documents=documents,
        prompt=prompt,
        operation=operation,
        action_label=action_label,
        multi_select=multi_select,
        min_selection=min_selection,
    )


async def stream_agent_response(
    history: list[dict],
    session_id: str = "",
    user_id: str = "",
    user_role: str = "MEMBER",
    tenant_id: str = "default",
    current_message: str | None = None,
    timezone_name: str = "UTC",
    timezone_source: str = "unknown",
    timezone_confirmed: bool = False,
    turn_key: str = "",
) -> AsyncGenerator[AgentStreamEvent, None]:
    """
    Run the LangGraph agent and stream response tokens.

    history    — list of {"role": "user"|"assistant", "content": "..."} dicts.
                 Last entry is the current user message.
    session_id — scopes pending action approval storage.
    user_id    — injected by gateway (X-User-Id); passed to plugin registry for
                 per-user token resolution and permission checks.
    """
    turn_started_at = time.time()
    lc_messages = []
    for msg in history:
        role = msg.get("role", "")
        content = str(msg.get("content", "") or "")
        extra = {"message_id": msg["id"]} if msg.get("id") is not None else {}
        if role == "user" and content:
            lc_messages.append(HumanMessage(content=content, additional_kwargs=extra))
        elif role == "assistant" and content:
            lc_messages.append(AIMessage(content=content, additional_kwargs=extra))

    # UI action commands are intentionally not persisted as transport strings.
    # The human-readable label is retained in history while the current request
    # receives its structured action payload for the LLM agent loop.
    if current_message:
        if lc_messages and isinstance(lc_messages[-1], HumanMessage):
            lc_messages[-1] = HumanMessage(content=current_message)
        else:
            lc_messages.append(HumanMessage(content=current_message))

    # Pending actions are scoped to the verified tenant, user and session.
    scoped_tenant_id = str(tenant_id or settings.DEFAULT_TENANT_ID)[:64]
    pending_actions = await _load_pending_actions(scoped_tenant_id, user_id, session_id)
    approved_actions = await _load_approved_actions(scoped_tenant_id, user_id, session_id)
    inflight_actions = await _load_inflight_actions(scoped_tenant_id, user_id, session_id)

    memory = await load_memory(session_id, scoped_tenant_id, user_id)
    from package.app.agent.conversation_summary import load_conversation_summary_state_sync
    rolling_summary, summary_cursor = await asyncio.to_thread(
        load_conversation_summary_state_sync, session_id, scoped_tenant_id, user_id,
    )
    from package.app.agent.user_memory import load_user_memory_context_sync
    from package.app.agent.context_pack import assemble_context_pack, build_context_pack
    current_text = next(
        (str(message.content) for message in reversed(lc_messages) if isinstance(message, HumanMessage)),
        "",
    )
    memory_query = current_text[:500]
    # Token-budgeted history + summary + semantic retrieval of older turns. Runs
    # concurrently with user-memory retrieval below; retrieval is fail-open.
    context_pack_task = asyncio.create_task(build_context_pack(
        lc_messages, rolling_summary, tenant_id=scoped_tenant_id, user_id=user_id,
        session_id=session_id, query=current_text[:1000],
        history_truncated=len(history) >= int(settings.HISTORY_LOAD_MESSAGES),
        summary_cursor=summary_cursor,
    ), name="context-pack")
    user_memory_text = ""
    memory_retrieval_succeeded = False
    retrieval_started = asyncio.get_running_loop().time()
    retrieval_deadline = float(settings.MEMORY_RETRIEVAL_DEADLINE_SECONDS)
    if settings.MEMORY_RETRIEVAL_ENABLED:
        try:
            from package.app.agent.memory_service import retrieve_memory_context
            fallback_reserve = min(0.5, max(0.1, retrieval_deadline * 0.1))
            memory_context = await asyncio.wait_for(
                retrieve_memory_context(
                    scoped_tenant_id,
                    user_id,
                    session_id,
                    memory_query,
                    token_budget=settings.MEMORY_CONTEXT_TOKEN_BUDGET,
                    working_memory=memory,
                ),
                timeout=max(0.1, retrieval_deadline - fallback_reserve),
            )
            user_memory_text = str(memory_context.text or "")
            memory_retrieval_succeeded = True
        except Exception as exc:
            logger.warning("memory_context_fallback error_type=%s", type(exc).__name__)
    if not settings.MEMORY_RETRIEVAL_ENABLED:
        user_memory_context = await asyncio.to_thread(
            load_user_memory_context_sync, scoped_tenant_id, user_id, query=memory_query,
        )
        user_memory_text = str(user_memory_context.get("text") or "")
    elif not memory_retrieval_succeeded:
        remaining = retrieval_deadline - (asyncio.get_running_loop().time() - retrieval_started)
        if remaining > 0:
            try:
                user_memory_context = await asyncio.wait_for(
                    asyncio.to_thread(
                        load_user_memory_context_sync, scoped_tenant_id, user_id, query=memory_query,
                    ),
                    timeout=remaining,
                )
                user_memory_text = str(user_memory_context.get("text") or "")
            except asyncio.TimeoutError:
                logger.warning("legacy_memory_fallback_timed_out")
            except Exception as exc:
                logger.warning("legacy_memory_fallback_failed error_type=%s", type(exc).__name__)
    try:
        context_pack = await context_pack_task
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("context_pack_failed error_type=%s", type(exc).__name__)
        context_pack = assemble_context_pack(lc_messages, rolling_summary, summary_cursor=summary_cursor)
    logger.info("context_pack session=%s stats=%s", session_id, context_pack.stats())
    initial_state: AgentState = {
        "context_pack":         context_pack,
        "messages":             lc_messages,
        "turn_started_at":      turn_started_at,
        "session_id":           session_id,
        "user_id":              user_id,
        "user_role":            user_role or "MEMBER",
        "tenant_id":            scoped_tenant_id,
        "pending_actions":       pending_actions,
        "approved_actions":      approved_actions,
        "inflight_actions":      inflight_actions,
        "timezone":             str(timezone_name or "UTC")[:64],
        "timezone_source":       str(timezone_source or "unknown")[:30],
        "timezone_confirmed":    bool(timezone_confirmed),
        "history":              history,
        "memory":               memory,
        "rolling_summary":      rolling_summary,
        "user_memory_text":     user_memory_text,
        "rag_chunks":           [],
        "rag_sources":          [],
        "tool_output":          None,
        "intent":               "",
        "operation":            "",
        "target":               "",
        "entities":             {},
        "error":                "",
        "pending_confirmation": {},
        "action_confirmed":     False,
        "required_plugins":      [],
        "approved_steps":        [],
        "envelopes":             [],
        "sources":               [],
        "auth_errors":           [],
        "execution_steps":       [],
        "tool_params":           {},
        "selected_tool":         "",
        "plugin_required":       "",
        "evidence":              [],
        "citations":             [],
        "verification":          {},
        "trace_id":              str(turn_key or new_trace_id())[:64],
        "query_transformed":    "",
        "retrieval_time":       0.0,
        "generation_time":      0.0,
        "reranker_used":        False,
        "retrieved_chunk_ids":  [],
    }

    _undeclared = set(initial_state) - set(getattr(AgentState, "__annotations__", {}))
    if _undeclared:
        # LangGraph silently drops input keys that the state schema lacks.
        logger.error("agent_state_keys_not_declared keys=%s", sorted(_undeclared))

    graph = get_graph()
    streamed_tokens = False
    streamed_parts: list[str] = []
    state_accumulator: dict[str, Any] = {}
    emitted_status = False
    suppress_model_stream = False

    # Activity tracking: step_id → start_time (monotonic)
    _step_start_times: dict[str, float] = {}
    # Track which steps we've emitted activity events for (avoid duplicates)
    _emitted_activities: set[str] = set()

    from package.app.agent.llm_usage import begin_turn_usage, log_turn_usage
    turn_usage = begin_turn_usage()

    try:
        # Emit planning_started immediately — gives the frontend its first real activity.
        # asyncio.sleep(0) after each yield surrenders control to the event loop so
        # the HTTP response buffer can flush this event before the next one is produced.
        yield _event("status", message="Understanding your request...")
        await asyncio.sleep(0)
        yield _activity_event(
            step_id="__planning__",
            tool_name="",
            plugin="",
            status="running",
        )
        await asyncio.sleep(0)

        async for event in graph.astream_events(initial_state, version="v2"):
            kind = event.get("event", "")
            data = event.get("data") or {}
            output = data.get("output") if isinstance(data, dict) else None

            # LangGraph emits partial node outputs. Merge them rather than invoking
            # the graph a second time (which could execute plugins twice).
            if isinstance(output, dict):
                state_accumulator.update(output)

            if kind == "on_custom_event" and event.get("name") == "wl_activity":
                payload = data if isinstance(data, dict) else {}
                step_id = str(payload.get("step_id") or "")
                if payload.get("status") == "running" and step_id:
                    _step_start_times[step_id] = time.monotonic()
                    if not emitted_status:
                        emitted_status = True
                        yield _event("status", message="Checking the connected services...")
                    if "__planning__" not in _emitted_activities:
                        _emitted_activities.add("__planning__")
                        yield _activity_event(step_id="__planning__", tool_name="", plugin="", status="completed")
                    if step_id not in _emitted_activities:
                        _emitted_activities.add(step_id)
                        yield _activity_event(
                            step_id, str(payload.get("tool_name") or ""), str(payload.get("plugin") or ""), "running",
                        )
                elif step_id:
                    start_t = _step_start_times.get(step_id)
                    yield _activity_event(
                        step_id, str(payload.get("tool_name") or ""), str(payload.get("plugin") or ""),
                        str(payload.get("status") or "completed"),
                        duration_ms=payload.get("duration_ms") or (int((time.monotonic() - start_t) * 1000) if start_t else None),
                        error=payload.get("error"),
                    )
                await asyncio.sleep(0)

            elif kind == "on_chain_end" and event.get("name") == "agent_loop":
                loop_result = output if isinstance(output, dict) else {}
                if "__planning__" not in _emitted_activities:
                    _emitted_activities.add("__planning__")
                    yield _activity_event(step_id="__planning__", tool_name="", plugin="", status="completed")
                    await asyncio.sleep(0)
                waiting = [a for a in loop_result.get("awaiting_confirmation") or [] if a.get("action_id")]
                if waiting:
                    yield _event("approval_required", items=[
                        {k: str(a.get(k) or "") for k in ("action_id", "plugin", "category", "summary")}
                        for a in waiting
                    ])
                if loop_result.get("action_results"):
                    yield _event("approval_result", items=loop_result["action_results"])
                envelopes = loop_result.get("envelopes") or []
                # Final dispatch statuses were already streamed live per tool call;
                # the remaining work is to publish the sources that were discovered.
                for src_event in _source_events_from_envelopes(
                    envelopes, citations=state_accumulator.get("citations")
                ):
                    yield src_event
                    await asyncio.sleep(0)
                if loop_result.get("execution_steps"):
                    yield _activity_event(step_id="__synthesis__", tool_name="", plugin="", status="running")
                    await asyncio.sleep(0)

            elif kind == "on_chain_end" and event.get("name") == "llm":
                if state_accumulator.get("execution_steps"):
                    yield _activity_event(step_id="__synthesis__", tool_name="", plugin="", status="completed")
                    await asyncio.sleep(0)

                # Emit verification metadata when the document path produced a verdict.
                # Only the allowlisted verdict and a bounded reason are forwarded;
                # answer text and evidence are never included.
                _VERDICT_ALLOWLIST = {"verified", "unverified", "skipped", "failed"}
                _verification = state_accumulator.get("verification") or {}
                _verdict = str(_verification.get("verdict") or "")
                if _verdict not in _VERDICT_ALLOWLIST:
                    _verdict = "skipped"
                if _verdict != "skipped":
                    _raw_reason = str(_verification.get("reason") or "")
                    _reason = _raw_reason[:200].strip()
                    yield _event("verification_complete", verdict=_verdict, reason=_reason)
                    await asyncio.sleep(0)

            # Never expose nested map/reduce summary LLM tokens. They are intermediate
            # calls made inside llm_node; the final complete summary is emitted once.
            if kind == "on_chat_model_stream" and not suppress_model_stream:
                node_name = event.get("metadata", {}).get("langgraph_node", "")
                if node_name and node_name != "llm":
                    continue
                chunk = data.get("chunk") if isinstance(data, dict) else None
                if chunk and hasattr(chunk, "content") and chunk.content:
                    token = str(chunk.content)
                    streamed_tokens = True
                    streamed_parts.append(token)
                    yield _event("token", text=token)

        # The selected-document summary and direct tool/plugin responses may not
        # generate stream events. Read the final merged state instead of calling
        # the graph a second time.
        messages = state_accumulator.get("messages", [])
        last_ai = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)),
            None,
        )
        if not streamed_tokens:
            if last_ai and last_ai.content:
                selector = _selector_event(str(last_ai.content))
                if selector:
                    yield selector
                else:
                    yield _event("token", text=str(last_ai.content))
        elif last_ai is not None and isinstance(last_ai.content, str) and last_ai.content.strip():
            # The model's raw tokens were streamed as they arrived, but llm_node then
            # finalises the answer: verification rewrites, cleaned citations, the
            # deterministic source-coverage / failed-source notes and the Sources list.
            # Those exist only in the final message, so without this the user (and the
            # saved history that later follow-ups read) would keep the unverified draft.
            # Tell the client to replace the draft only when the two really differ.
            final_text = last_ai.content
            if (
                not final_text.lstrip().startswith("__DOCUMENT_SELECTOR__")
                and " ".join(final_text.split()) != " ".join("".join(streamed_parts).split())
            ):
                logger.info(
                    "stream_final_reconciled session=%s streamed_chars=%d final_chars=%d",
                    session_id, len("".join(streamed_parts)), len(final_text),
                )
                yield _event("replace", text=final_text)

        document_ids = []
        params = state_accumulator.get("tool_params") or {}
        if isinstance(params, dict):
            value = params.get("doc_ids") or params.get("document_ids")
            if isinstance(value, str):
                value = [value]
            if isinstance(value, list):
                document_ids = [str(v) for v in value if v]
            elif params.get("doc_id"):
                document_ids = [str(params.get("doc_id"))]
        done_payload = {"document_ids": document_ids, "intent": state_accumulator.get("intent", "")}
        yield _event("done", **done_payload)

    except Exception as exc:
        logger.exception("Agent graph error session=%s: %s", session_id, exc)
        yield _event("error", message=_llm_error_message(exc))
        yield _event("done")
    finally:
        log_turn_usage(session_id, turn_usage)


async def warmup() -> None:
    """Compile the graph and validate that the configured remote LLM is reachable."""
    try:
        get_graph()
        get_llm()
        logger.info("Agent warmup complete provider=%s model=%s", settings.LLM_PROVIDER, settings.MODEL_NAME)
    except Exception as exc:
        logger.warning("Agent warmup failed (non-fatal): %s", exc)

    import litellm
    from package.app.agent.llm_factory import get_agent_completion_config
    try:
        config = get_agent_completion_config(settings.PLANNER_MODEL, max_tokens=16)
        await asyncio.wait_for(
            litellm.acompletion(messages=[{"role": "user", "content": "ping"}], **config),
            timeout=15,
        )
        logger.info("Agent planner probe ok model=%s", settings.PLANNER_MODEL)
    except Exception as exc:
        logger.error(
            "Agent planner probe FAILED model=%s status=%s message=%s",
            settings.PLANNER_MODEL,
            getattr(exc, "status_code", None),
            str(exc)[:300],
        )
