"""LangGraph orchestration for the dynamic agent.

load_context -> agent_loop (cyclic inside the node: model -> tool executor -> model)
-> respond. The respond node is registered as "llm" so the SSE layer, which streams
tokens only from that node, keeps working.
"""
from __future__ import annotations
import logging
from langgraph.graph import StateGraph, START, END
from package.app.agent.state import AgentState
from package.app.agent.nodes import load_context_node, route_after_context
from package.app.agent.agent_loop import agent_loop_node
from package.app.agent.respond import llm_node

logger = logging.getLogger(__name__)


def _build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("load_context", load_context_node)
    graph.add_node("agent_loop", agent_loop_node)
    graph.add_node("llm", llm_node)

    graph.add_edge(START, "load_context")
    graph.add_conditional_edges(
        "load_context", route_after_context, {"agent_loop": "agent_loop", "respond": "llm"},
    )
    graph.add_edge("agent_loop", "llm")
    graph.add_edge("llm", END)
    return graph


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Compiling Nexesis agent graph...")
        _compiled_graph = _build_graph().compile()
        logger.info("LangGraph agent graph compiled successfully.")
    return _compiled_graph
