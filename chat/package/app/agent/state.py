"""Minimal shared state for the WhiteLotus agent graph."""
from __future__ import annotations
from typing import Annotated, Any
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(dict):
    messages: Annotated[list[BaseMessage], add_messages]
    session_id: str
    turn_started_at: float
    user_id: str
    user_role: str
    tenant_id: str
    timezone: str
    timezone_source: str
    timezone_confirmed: bool
    planner_degraded: bool
    history: list[dict]
    memory: dict[str, Any]
    error: str

    original_question: str
    conversation_summary: str
    rolling_summary: dict[str, Any]
    context_pack: Any
    user_memory_text: str
    pending_draft: str
    pending_confirmation: dict
    pending_actions: list[dict[str, Any]]
    approved_actions: list[dict[str, Any]]
    inflight_actions: list[dict[str, Any]]
    action_confirmed: bool

    intent: str
    operation: str
    sources: list[str]
    target: str
    entities: dict[str, Any]
    plan_confidence: float
    should_use_rag: bool

    selected_tool: str
    plugin_required: str
    required_plugins: list[str]
    connected_plugins: list[str] | None
    connected_plugins_known: bool
    tool_params: dict[str, Any]
    execution_steps: list[dict[str, Any]]

    auth_status: str
    auth_errors: list[str]
    tool_call_log: str
    tool_output: str | None

    rag_chunks: list[str]
    rag_sources: list[str]
    evidence: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    verification: dict[str, Any]

    query_transformed: str
    retrieval_time: float
    generation_time: float
    reranker_used: bool
    retrieved_chunk_ids: list[str]
    trace_id: str
    envelopes: list[dict[str, Any]]
    source_notes: list[str]
    source_coverage: list[str]
    execution_status: str
    cancel_pending: bool
    direct_response: bool
    provenance: list[dict[str, Any]]
    tool_call_logs: list[dict[str, Any]]
    confirmation_prompt: str
    page_info: dict[str, Any] | None

    # Agent loop
    user_text_corpus: str
    approved_steps: list[dict[str, Any]]
    response_brief: str
    limit_notice: str
    loop_stop_reason: str
    requested_mutation: bool
    requested_operation_kinds: list[str]
    selection_payload: str
    awaiting_confirmation: list[dict[str, Any]]
    action_results: list[dict[str, str]]
