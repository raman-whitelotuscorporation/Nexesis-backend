"""
MCP Tool Executor — Nexesis

Routes all plugin tool calls through the chat service internal dispatch
endpoint (POST /api/chat-svc/internal/dispatch/call) so that every MCP
tools/call request inherits:
  - permission checks  (DB-backed, per-user)
  - rate limiting      (Redis sliding window)
  - audit logging      (fire-and-forget)

Local utility tools (get_current_datetime, calculate, search_knowledge_base)
have no plugin in the registry and continue to run locally.

MCP tool name → registry tool name translation is handled by the
_MCP_TO_REGISTRY map below.  When the MCP server fetches dynamic schemas
from /api/chat-svc/tools/schemas the names are already registry names, so
no translation is needed for those calls.  The map covers the static
fallback names defined in schemas.py.
"""
from __future__ import annotations
import logging
import httpx
from sharedlib.http_client import CHAT_CLIENT, pooled_request_client
from package.app.settings import settings

logger = logging.getLogger(__name__)

# ── Local utility tools ───────────────────────────────────────────────────────
# These have no plugin in the chat registry; they run in-process.
_LOCAL_TOOLS = frozenset([
    "get_current_datetime",
    "calculate",
    "search_knowledge_base",
])

# ── MCP static name → registry tool name ─────────────────────────────────────
# Only needed when the MCP server falls back to the static MCP_TOOLS list.
# Dynamic schemas already use registry names, so those pass through unchanged.
_MCP_TO_REGISTRY: dict[str, tuple[str, str]] = {
    "get_jira_info":    ("jira", "search_issues"),  # jira plugin
    "slack_channels":   ("slack", "list_channels"),
    "slack_send":       ("slack", "send_message"),
    "gmail_read_inbox": ("email", "read_inbox"),
    "gmail_search":     ("email", "search_emails"),
    "gmail_draft":      ("email", "draft_email"),
    "gmail_send":       ("email", "send_email"),
}


async def _run_local(
    name: str,
    args: dict,
    user_id: str = "",
    user_role: str = "MEMBER",
    tenant_id: str = "default",
) -> str:
    """Execute a local utility tool that has no plugin in the registry."""
    if name == "get_current_datetime":
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        return (
            f"Current date and time (UTC): "
            f"{now.strftime('%A, %B %d, %Y')} at {now.strftime('%H:%M:%S')} UTC"
        )

    if name == "calculate":
        import ast, math, operator
        expression = str(args.get("expression", ""))
        if not expression.strip() or len(expression) > 256:
            return "Could not evaluate the expression: input must be between 1 and 256 characters."
        _SAFE_OPS = {
            ast.Add: operator.add, ast.Sub: operator.sub,
            ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.Mod: operator.mod,
            ast.USub: operator.neg,
        }
        def _eval(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                value = float(node.value)
                if not math.isfinite(value) or abs(value) > 1e100:
                    raise ValueError("number is outside the supported range")
                return value
            if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
                left, right = _eval(node.left), _eval(node.right)
                if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                    raise ValueError("exponent is outside the supported range")
                value = _SAFE_OPS[type(node.op)](left, right)
                if not math.isfinite(value) or abs(value) > 1e100:
                    raise ValueError("result is outside the supported range")
                return value
            if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
                value = _SAFE_OPS[type(node.op)](_eval(node.operand))
                if not math.isfinite(value) or abs(value) > 1e100:
                    raise ValueError("result is outside the supported range")
                return value
            raise ValueError("unsupported expression")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            return f"Result: {_eval(tree.body):g}"
        except Exception as e:
            return f"Could not evaluate '{expression}': {e}"

    if name == "search_knowledge_base":
        query = str(args.get("query") or "").strip()
        if not user_id:
            return "I couldn't identify your account, so I can't search company documents."
        if not query:
            return "No search query was provided."
        try:
            from sharedlib.communication import acall_service
            response = await acall_service(
                request_data={
                    "method": "search",
                    "request": {
                        "query": query,
                        "top_k": 3,
                        "user_id": user_id,
                        "user_role": user_role,
                        "tenant_id": tenant_id,
                        "document_ids": [],
                    },
                },
                destination=settings.EXCHANGE_RAG,
                source=settings.EXCHANGE_INTEGRATIONS,
                timeout=15.0,
            )
            payload = response.get("response") if isinstance(response.get("response"), dict) else {}
            if response.get("code") == 200:
                results = payload.get("results", [])
                chunks = [
                    str(item.get("content") or "")
                    for item in results
                    if isinstance(item, dict) and float(item.get("score") or 0) >= 0.3
                    and item.get("content")
                ]
                return "\n\n---\n".join(chunks) if chunks else "No relevant documents found."
        except Exception as e:
            logger.warning("RAG error: %s", e)
        return "Knowledge base is temporarily unavailable."

    return f"Unknown local tool: {name}"


async def _dispatch_via_registry(
    tool_name: str,
    arguments: dict,
    user_id: str,
    plugin_name: str = "",
    tenant_id: str = "default",
) -> str:
    """
    Call the chat service internal dispatch endpoint.
    All plugin tool calls go through this path so they inherit
    permissions, rate limiting, and audit logging from plugin_registry.dispatch().

    Raises PermissionError if the registry denies the call.
    Raises RuntimeError if the chat service is unreachable.
    """
    url = f"{settings.CHAT_SERVICE_URL}/api/chat-svc/internal/dispatch/call"
    try:
        async with pooled_request_client(CHAT_CLIENT, timeout=15.0) as c:
            payload = {
                "tool_name": tool_name,
                "arguments": arguments,
                "tenant_id": str(tenant_id or "default")[:64],
            }
            if plugin_name:
                payload["plugin_name"] = plugin_name
            r = await c.post(
                url,
                json=payload,
                headers={
                    "X-Internal-Secret": settings.INTERNAL_SECRET,
                    "X-User-Id": user_id,
                    "X-Tenant-Id": str(tenant_id or "default")[:64],
                },
            )
    except Exception as e:
        logger.warning(
            "mcp dispatch failed tool=%s error_type=%s",
            tool_name, type(e).__name__,
        )
        raise RuntimeError(
            f"Chat service is temporarily unavailable. Could not execute tool '{tool_name}'."
        ) from e

    if r.status_code == 401:
        raise PermissionError("MCP dispatch: invalid internal secret")
    if r.status_code == 404:
        raise ValueError(f"Unknown tool: {tool_name}")
    if r.status_code != 200:
        logger.warning("mcp dispatch rejected tool=%s status=%s", tool_name, r.status_code)
        raise RuntimeError("Plugin dispatch failed. Please retry or reconnect the integration.")

    data = r.json()
    if data.get("is_error"):
        error_type = data.get("error_type", "")
        if error_type == "permission":
            raise PermissionError(data["result"])
        raise RuntimeError(data["result"])

    return data["result"]


async def execute_tool(
    name: str,
    args: dict,
    user_id: str = "",
    user_role: str = "MEMBER",
    tenant_id: str = "default",
) -> str:
    """
    Execute a named MCP tool.

    Local utility tools run in-process.
    All plugin tools are routed through the chat service registry so that
    permissions, rate limiting, and audit logging are enforced uniformly.

    Raises PermissionError for auth/permission failures (MCP server returns
    these as isError=True content, not JSON-RPC errors).
    """
    logger.info("mcp execute_tool name=%s user=%s args=%s", name, user_id, list(args.keys()))

    # Local tools — no plugin, no registry
    if name in _LOCAL_TOOLS:
        return await _run_local(name, args, user_id, user_role, tenant_id)

    # Dynamic schemas qualify only colliding tool names as plugin__tool.
    # Static fallback aliases also retain their owning plugin explicitly.
    if "__" in name:
        plugin_name, registry_name = name.split("__", 1)
        if plugin_name and registry_name:
            return await _dispatch_via_registry(
                registry_name, args, user_id, plugin_name=plugin_name, tenant_id=tenant_id
            )

    target = _MCP_TO_REGISTRY.get(name)
    if target:
        plugin_name, registry_name = target
        return await _dispatch_via_registry(
            registry_name, args, user_id, plugin_name=plugin_name, tenant_id=tenant_id
        )

    return await _dispatch_via_registry(name, args, user_id, tenant_id=tenant_id)
