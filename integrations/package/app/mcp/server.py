"""
Nexesis — MCP Server (Model Context Protocol 2024-11-05)

Streamable HTTP transport at /mcp.

Implements:
  initialize                          — capabilities + skills extension
  tools/list                          — live tool catalog (static fallback) with securitySchemes
  tools/call                          — executes tool, returns content + structuredContent + _meta
  skills/list / skills/get            — skill catalog with SHA-256 digests
  resources/read                      — skill files + ui:// widget HTML
  ping
  GET /.well-known/oauth-protected-resource  — RFC 9728 protected resource metadata
"""
from __future__ import annotations
import hashlib
import hmac
import logging
import pathlib
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from package.app.mcp.tool_executor import execute_tool
from package.app.mcp.schemas import MCP_TOOLS
from package.app.settings import settings
from sharedlib.http_client import CHAT_CLIENT, pooled_request_client

logger = logging.getLogger(__name__)
router = APIRouter()

_SKILLS_ROOT = pathlib.Path("/opt/app/plugin/skills")
_UI_ROOT     = pathlib.Path("/opt/app/package/app/mcp/ui")

_schema_cache: list[dict] = []
_schema_cache_ts: float = 0.0
_SCHEMA_CACHE_TTL = 60.0  # seconds

# Tools that never touch user data and may run without a login.
_PUBLIC_TOOLS = frozenset({"get_current_datetime", "calculate"})


async def _get_tools() -> list[dict]:
    """
    Fetch live tool schemas from the chat service.
    Falls back to static MCP_TOOLS if the chat service is unreachable.
    Result is cached for _SCHEMA_CACHE_TTL seconds.
    """
    global _schema_cache, _schema_cache_ts
    import time
    if _schema_cache and (time.monotonic() - _schema_cache_ts) < _SCHEMA_CACHE_TTL:
        return _schema_cache
    try:
        import httpx
        async with pooled_request_client(CHAT_CLIENT, timeout=3.0) as c:
            r = await c.get(f"{settings.CHAT_SERVICE_URL}/api/chat-svc/tools/schemas")
            if r.status_code == 200:
                _schema_cache = r.json()
                _schema_cache_ts = time.monotonic()
                logger.info("mcp dynamic_schemas loaded count=%d", len(_schema_cache))
                return _schema_cache
    except Exception as e:
        logger.warning("mcp schema fetch failed, using static fallback: %s", e)
    return MCP_TOOLS

# ── MCP Protocol version ────────────────────────────────────────────────────────────────────

MCP_VERSION        = "2024-11-05"
PROTOCOL_VERSION   = MCP_VERSION
SERVER_NAME        = "whitelotus-ai"
SERVER_VERSION     = "1.0.0"


def _extract_identity(request: Request) -> dict[str, str]:
    """Return a trusted identity from a secret-protected internal header or signed JWT."""
    uid = request.headers.get("X-User-Id", "")
    internal_secret = request.headers.get("X-Internal-Secret", "")
    if (
        uid
        and settings.INTERNAL_SECRET
        and internal_secret
        and hmac.compare_digest(internal_secret, settings.INTERNAL_SECRET)
    ):
        return {
            "user_id": uid,
            "user_role": request.headers.get("X-User-Role", "MEMBER"),
            "tenant_id": request.headers.get("X-Tenant-Id", settings.DEFAULT_TENANT_ID),
        }

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return {"user_id": "", "user_role": "MEMBER", "tenant_id": ""}

    token = auth.removeprefix("Bearer ").strip()
    try:
        from jose import jwt
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            # A token that carries an audience must be addressed to THIS server.
            audience=settings.MCP_SERVER_URL or None,
        )
        # Only access tokens are accepted; a refresh token must never authorize tool calls.
        if payload.get("kind") != "access":
            return {"user_id": "", "user_role": "MEMBER", "tenant_id": ""}
        user_id = payload.get("sub", "")
        if not isinstance(user_id, str) or not user_id.strip():
            return {"user_id": "", "user_role": "MEMBER", "tenant_id": ""}
        return {
            "user_id": user_id,
            "user_role": str(payload.get("role") or "MEMBER").upper(),
            "tenant_id": str(payload.get("tenant_id") or settings.DEFAULT_TENANT_ID),
        }
    except Exception:
        logger.warning("mcp jwt verification failed — treating as anonymous")
        return {"user_id": "", "user_role": "MEMBER", "tenant_id": ""}


def _extract_user_id(request: Request) -> str:
    """Compatibility helper for callers that only need the verified user ID."""
    return _extract_identity(request)["user_id"]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _ok(id_: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _err(id_: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def _sha256(path: pathlib.Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _skill_uri(skill_name: str, rel: str) -> str:
    return f"skill://{SERVER_NAME}/{skill_name}/{rel}"


def _build_skill_entry(skill_dir: pathlib.Path) -> dict | None:
    """Build a skills/list entry for one skill directory."""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return None

    skill_name = skill_dir.name

    # Parse frontmatter (--- key: value --- block)
    frontmatter: dict[str, str] = {}
    lines = skill_md.read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            if ":" in line:
                k, _, v = line.partition(":")
                frontmatter[k.strip()] = v.strip()

    # Collect all resource files: SKILL.md + everything under references/ and agents/
    resources = []
    for rel_path in sorted(skill_dir.rglob("*")):
        if rel_path.is_file():
            rel = rel_path.relative_to(skill_dir).as_posix()
            resources.append({
                "uri":    _skill_uri(skill_name, rel),
                "digest": _sha256(rel_path),
            })

    return {
        "uri":         _skill_uri(skill_name, "SKILL.md"),
        "frontmatter": frontmatter,
        "resources":   resources,
    }


def _all_skill_entries() -> list[dict]:
    if not _SKILLS_ROOT.exists():
        return []
    entries = []
    for d in sorted(_SKILLS_ROOT.iterdir()):
        if d.is_dir():
            entry = _build_skill_entry(d)
            if entry:
                entries.append(entry)
    return entries


# ── /mcp endpoint ─────────────────────────────────────────────────────────────

@router.post("/mcp")
async def mcp_endpoint(request: Request):
    """
    Streamable HTTP MCP endpoint.
    Handles JSON-RPC 2.0 messages for the MCP protocol.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(_err(None, -32700, "Parse error"), status_code=400)

    identity = _extract_identity(request)

    # MCP authorization: a protected tool call without a valid token must be answered
    # with HTTP 401 + WWW-Authenticate. That is what makes an MCP client (e.g. Claude)
    # start the OAuth login; a 200 "isError" reply would leave the user stuck.
    if not identity["user_id"] and _needs_auth(body):
        return _unauthorized()

    if isinstance(body, list):
        results = [await _handle_message(msg, **identity) for msg in body]
        return JSONResponse(results)

    result = await _handle_message(body, **identity)
    return JSONResponse(result)


def _needs_auth(body: Any) -> bool:
    msgs = body if isinstance(body, list) else [body]
    for msg in msgs:
        if not isinstance(msg, dict) or msg.get("method") != "tools/call":
            continue
        params = msg.get("params")
        name = params.get("name", "") if isinstance(params, dict) else ""
        if name not in _PUBLIC_TOOLS:
            return True
    return False


def _unauthorized() -> JSONResponse:
    metadata = f"{settings.MCP_SERVER_URL}/.well-known/oauth-protected-resource"
    return JSONResponse(
        _err(None, -32001, "Authentication required"),
        status_code=401,
        headers={"WWW-Authenticate": f'Bearer resource_metadata="{metadata}"'},
    )


async def _handle_message(
    msg: dict,
    user_id: str = "",
    user_role: str = "MEMBER",
    tenant_id: str = "default",
) -> dict:
    id_     = msg.get("id")
    method  = msg.get("method", "")
    params  = msg.get("params", {})

    logger.info("mcp method=%s id=%s", method, id_)

    # ── initialize ────────────────────────────────────────────────────────────
    if method == "initialize":
        return _ok(id_, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools":     {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts":   {},
                "extensions": {
                    "io.modelcontextprotocol/skills": {}
                },
            },
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            # Front-load the most important cross-tool guidance in ≤512 chars.
            "instructions": (
                "Always call gmail_draft before gmail_send — never send without user approval. "
                "Confirm channel and message with the user before calling slack_send. "
                "READ tools (search, list, get) execute automatically. "
                "WRITE tools (gmail_send, slack_send) require explicit user confirmation."
            ),
        })

    # ── notifications/initialized — no response ───────────────────────────────
    if method == "notifications/initialized":
        return {}

    # ── tools/list ────────────────────────────────────────────────────────────
    if method == "tools/list":
        return _ok(id_, {"tools": await _get_tools()})

    # ── tools/call ────────────────────────────────────────────────────────────
    if method == "tools/call":
        tool_name = params.get("name", "")
        arguments = params.get("arguments") or {}

        if not tool_name:
            return _err(id_, -32602, "Missing tool name")

        # Check tool exists
        known = {t["name"] for t in await _get_tools()}
        if tool_name not in known:
            return _err(id_, -32601, f"Unknown tool: {tool_name}")

        if not user_id and tool_name not in _PUBLIC_TOOLS:
            return _ok(id_, {
                "content": [{"type": "text", "text": "Authentication required."}],
                "isError": True,
            })

        try:
            result_text = await execute_tool(
                tool_name,
                arguments,
                user_id=user_id,
                user_role=user_role,
                tenant_id=tenant_id,
            )
            return _ok(id_, {
                "content": [{"type": "text", "text": result_text}],
                "isError": False,
            })
        except PermissionError as e:
            return _ok(id_, {
                "content": [{"type": "text", "text": str(e)}],
                "isError": True,
            })
        except Exception as e:
            logger.error(
                "mcp tools/call failed tool=%s error_type=%s",
                tool_name, type(e).__name__,
            )
            return _ok(id_, {
                "content": [{
                    "type": "text",
                    "text": "The tool failed to complete. Please retry or reconnect the integration.",
                }],
                "isError": True,
            })

    # ── skills/list ───────────────────────────────────────────────────────────
    if method == "skills/list":
        entries = _all_skill_entries()
        return _ok(id_, {"skills": entries})

    # ── skills/get ────────────────────────────────────────────────────────────
    if method == "skills/get":
        uri = params.get("uri", "")
        # uri format: skill://whitelotus-ai/<skill_name>/SKILL.md
        for entry in _all_skill_entries():
            if entry["uri"] == uri:
                return _ok(id_, entry)
        return _err(id_, -32602, f"Skill not found: {uri}")

    # ── resources/read ────────────────────────────────────────────────────────
    if method == "resources/read":
        uri = params.get("uri", "")

        # ui:// — serve widget HTML files
        ui_prefix = "ui://"
        if uri.startswith(ui_prefix):
            # uri format: ui://inbox_widget, ui://issues_widget, ui://draft_widget
            widget_name = uri[len(ui_prefix):].split("/")[0].split("?")[0]
            widget_file = _UI_ROOT / f"{widget_name}.html"
            if not widget_file.exists():
                return _err(id_, -32602, f"Widget not found: {uri}")
            try:
                widget_file.resolve().relative_to(_UI_ROOT.resolve())
            except ValueError:
                return _err(id_, -32602, "Path traversal not allowed")
            html = widget_file.read_text(encoding="utf-8")
            return _ok(id_, {
                "contents": [{
                    "uri":      uri,
                    "mimeType": "text/html;profile=mcp-app",
                    "text":     html,
                    "_meta": {
                        "ui": {"prefersBorder": True}
                    },
                }]
            })

        # skill:// — serve SKILL.md and supporting files
        skill_prefix = f"skill://{SERVER_NAME}/"
        if not uri.startswith(skill_prefix):
            return _err(id_, -32602, f"Unknown resource URI: {uri}")

        rel = uri[len(skill_prefix):]    # e.g. "email_management/SKILL.md"
        file_path = _SKILLS_ROOT / rel
        if not file_path.exists() or not file_path.is_file():
            return _err(id_, -32602, f"Resource not found: {uri}")

        try:
            file_path.resolve().relative_to(_SKILLS_ROOT.resolve())
        except ValueError:
            return _err(id_, -32602, "Path traversal not allowed")

        content = file_path.read_text(encoding="utf-8")
        return _ok(id_, {
            "contents": [{
                "uri":      uri,
                "mimeType": "text/markdown",
                "text":     content,
            }]
        })

    # ── ping ──────────────────────────────────────────────────────────────────
    if method == "ping":
        return _ok(id_, {})

    return _err(id_, -32601, f"Method not found: {method}")


# ── /.well-known/oauth-protected-resource ───────────────────────────────────────

@router.get("/.well-known/oauth-protected-resource")
async def oauth_protected_resource():
    """
    RFC 9728 Protected Resource Metadata.
    Claude fetches this first to discover the authorization server.
    authorization_servers always points to ourselves — we ARE the auth server.
    """
    auth_server = settings.MCP_AUTH_SERVER_URL or settings.MCP_SERVER_URL
    return JSONResponse({
        "resource":              settings.MCP_SERVER_URL,
        "authorization_servers": [auth_server],
        "scopes_supported":      ["integrations:read", "integrations:write"],
        "resource_documentation": f"{settings.MCP_SERVER_URL}/mcp/health",
    })


# ── /mcp/health ───────────────────────────────────────────────────────────────

@router.get("/mcp/health")
async def mcp_health():
    tools = await _get_tools()
    return {
        "status":   "ok",
        "server":   SERVER_NAME,
        "version":  SERVER_VERSION,
        "protocol": PROTOCOL_VERSION,
        "tools": len(tools),
        "dynamic": bool(_schema_cache),
    }
