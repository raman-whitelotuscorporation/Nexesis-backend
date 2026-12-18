"""
Plugin Registry — Whitelotus AI

Central registry that:
  1. Holds all registered plugins
  2. Exposes available tools per user (respecting permissions)
  3. Dispatches tool calls to the correct plugin
  4. Provides manifests for the frontend plugin marketplace

Architecture (from ChatGPT answer §22):
  Plugin Registry
       │
       ↓
  Check user permissions
       │
       ↓
  Available tools
       │
       ├── email.search
       ├── email.read
       ├── jira.search
       └── slack.send
       │
       ↓
  LangGraph

This means different users can have different tools available.
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
from sqlalchemy import select
from dataclasses import dataclass, field
from package.app.plugins.base import BasePlugin, ToolDefinition, ToolCategory
from package.app.plugins.tool_result import ToolResult
from package.app.plugins.permissions import permissions, PermissionResult
from package.app.settings import settings

logger = logging.getLogger(__name__)

# A provider result must not be blocked by a slow best-effort audit database write.
AUDIT_WRITE_TIMEOUT_SECONDS = 0.75


@dataclass
class ToolMetrics:
    """Metrics for a single tool."""
    call_count: int = 0
    error_count: int = 0
    total_latency_ms: int = 0
    last_called_at: float | None = None
    last_error: str | None = None


@dataclass
class PluginHealth:
    """Health status for a plugin."""
    connected: bool = False
    last_check: float | None = None
    error: str | None = None


class PluginRegistry:
    """
    Central registry for all Nexesis plugins.

    Usage:
        registry = PluginRegistry()
        registry.register(EmailPlugin())
        registry.register(JiraPlugin())

        # Get tools available to a specific user
        tools = registry.get_tools_for_user(user_id="user_123")

        # Dispatch a tool call
        result = await registry.dispatch(
            user_id="user_123",
            tool_name="email.search_emails",
            arguments={"sender": "Rahul", "subject": "deployment"},
        )
    """

    def __init__(self):
        self._plugins: dict[str, BasePlugin] = {}
        # Composite key registry: (plugin_name, tool_name) -> ToolDefinition
        self._tools: dict[tuple[str, str], ToolDefinition] = {}
        # Plugin health status
        self._health: dict[str, PluginHealth] = {}
        # Tool metrics: (plugin_name, tool_name) -> ToolMetrics
        self._metrics: dict[tuple[str, str], ToolMetrics] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, plugin: BasePlugin) -> None:
        """Register a plugin. Called at application startup."""
        self._plugins[plugin.name] = plugin
        # Index all tools with composite keys
        for tool in plugin.get_tools():
            key = (plugin.name, tool.name)
            self._tools[key] = tool
            self._metrics[key] = ToolMetrics()
        logger.info("plugin_registered name=%s tools=%d", plugin.name, len(plugin.get_tools()))

    def get_plugin(self, name: str) -> BasePlugin | None:
        return self._plugins.get(name)

    @property
    def all_plugins(self) -> list[BasePlugin]:
        return list(self._plugins.values())

    # ── Connectivity ──────────────────────────────────────────────────────────

    async def check_connectivity(self, plugin_name: str) -> bool:
        """Ping the plugin to check if it's configured and reachable."""
        plugin = self._plugins.get(plugin_name)
        if not plugin:
            return False
        try:
            result = await plugin.health_check()
            health = self._health.setdefault(plugin_name, PluginHealth())
            health.connected = result
            health.last_check = time.time()
            health.error = None
            return result
        except Exception as e:
            logger.warning("health_check failed plugin=%s err=%s", plugin_name, e)
            health = self._health.setdefault(plugin_name, PluginHealth())
            health.connected = False
            health.last_check = time.time()
            health.error = str(e)
            return False

    def get_health(self, plugin_name: str) -> PluginHealth:
        """Get health status for a plugin."""
        return self._health.get(plugin_name, PluginHealth())

    def is_connected(self, plugin_name: str) -> bool:
        """Return cached connectivity status (updated by check_connectivity)."""
        return self._health.get(plugin_name, PluginHealth()).connected

    # ── Tool Access ───────────────────────────────────────────────────────────

    def get_all_tools(self) -> list[ToolDefinition]:
        """Return all tools from all registered plugins."""
        return list(self._tools.values())

    def get_tool(self, plugin_name: str, tool_name: str) -> ToolDefinition | None:
        """Get a specific tool by composite key."""
        return self._tools.get((plugin_name, tool_name))

    def get_plugin_tools(self, plugin_name: str) -> list[ToolDefinition]:
        """Get all tools for a specific plugin."""
        return [t for (p, _), t in self._tools.items() if p == plugin_name]

    async def get_tools_for_user(self, user_id: str, tenant_id: str | None = None) -> list[ToolDefinition]:
        """
        Return tools available to a specific user.
        Filters based on:
          - Plugin connectivity (is it configured?)
          - User permissions (are they allowed to use this tool?)
        """
        available = []
        for plugin in self._plugins.values():
            connected = self.is_connected(plugin.name)
            for tool in plugin.get_tools():
                check = await permissions.check(
                    user_id=user_id,
                    plugin_name=plugin.name,
                    tool_name=tool.name,
                    tool_category=tool.category.value,
                    plugin_connected=connected,
                    tenant_id=tenant_id,
                )
                if check.result in (
                    PermissionResult.ALLOW,
                    PermissionResult.REQUIRES_CONFIRMATION,
                ):
                    available.append(tool)
        return available

    def find_tool(self, tool_name: str) -> tuple[BasePlugin, ToolDefinition] | tuple[None, None]:
        """Find which plugin owns a given tool name (legacy: first match)."""
        for (p, t), tool_def in self._tools.items():
            if t == tool_name:
                plugin = self._plugins.get(p)
                if plugin:
                    return plugin, tool_def
        return None, None

    def find_tool_by_composite(self, plugin_name: str, tool_name: str) -> tuple[BasePlugin, ToolDefinition] | tuple[None, None]:
        """Find plugin and tool by composite key."""
        key = (plugin_name, tool_name)
        tool_def = self._tools.get(key)
        if tool_def:
            plugin = self._plugins.get(plugin_name)
            return plugin, tool_def
        return None, None

    # ── Dispatch ──────────────────────────────────────────────────────────────

    async def dispatch(
        self,
        user_id: str,
        tool_name: str,
        arguments: dict,
        confirmed: bool = False,
        idempotency_key: str | None = None,
        tenant_id: str | None = None,
    ) -> ToolResult:
        """
        Execute a tool call on behalf of a user (legacy interface).

        Flow:
          1. Find plugin that owns this tool
          2. Check user permission
          3. Execute tool
          4. Return clean string result for LLM

        Raises:
          PermissionError  — user not allowed or plugin not connected
          ValueError       — unknown tool
        """
        owners = [p for (p, t) in self._tools if t == tool_name]
        if len(owners) > 1:
            # Never guess: e.g. slack.send_message vs teams.send_message.
            raise ValueError(
                f"Ambiguous tool '{tool_name}' (defined by {sorted(owners)}); "
                "use dispatch_composite(plugin_name, tool_name)."
            )
        plugin, tool_def = self.find_tool(tool_name)

        if plugin is None or tool_def is None:
            raise ValueError(f"Unknown tool: {tool_name}")

        return await self._dispatch_internal(
            user_id, plugin, tool_def, arguments, confirmed=confirmed,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
        )

    async def dispatch_composite(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        arguments: dict,
        confirmed: bool = False,
        idempotency_key: str | None = None,
        tenant_id: str | None = None,
        rate_limit_checked: bool = False,
        approval_verified: bool = False,
    ) -> ToolResult:
        """
        Execute a tool call using composite (plugin_name, tool_name) key.

        This is the preferred interface for the new architecture.
        """
        plugin, tool_def = self.find_tool_by_composite(plugin_name, tool_name)

        if plugin is None or tool_def is None:
            raise ValueError(f"Unknown tool: {plugin_name}.{tool_name}")

        return await self._dispatch_internal(
            user_id, plugin, tool_def, arguments, confirmed=confirmed,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            rate_limit_checked=rate_limit_checked,
            approval_verified=approval_verified,
        )

    async def _dispatch_internal(
        self,
        user_id: str,
        plugin: BasePlugin,
        tool_def: ToolDefinition,
        arguments: dict,
        confirmed: bool = False,
        idempotency_key: str | None = None,
        tenant_id: str | None = None,
        rate_limit_checked: bool = False,
        approval_verified: bool = False,
    ) -> ToolResult:
        """Internal dispatch logic shared by both interfaces."""
        # Permission check
        # Note: per-user OAuth connectivity is already validated by auth_node.
        # We pass connected=True here so OAuth plugins aren't blocked by the
        # global health-check which has no user token.
        check = await permissions.check(
            user_id=user_id,
            plugin_name=plugin.name,
            tool_name=tool_def.name,
            tool_category=tool_def.category.value,
            plugin_connected=True,
            tenant_id=tenant_id,
        )

        if check.result in (PermissionResult.DENY, PermissionResult.NOT_CONNECTED):
            await self._write_audit(
                user_id, plugin.name, tool_def.name, arguments,
                status="permission_denied", result_preview=check.reason, duration_ms=None,
                tenant_id=tenant_id,
            )
            raise PermissionError(
                f"You don't have permission to use {tool_def.name}."
            )

        needs_confirmation = (
            tool_def.requires_confirmation
            or tool_def.category in (ToolCategory.WRITE, ToolCategory.DESTRUCTIVE)
            or check.result == PermissionResult.REQUIRES_CONFIRMATION
        )
        # A boolean supplied by a caller is not proof of user consent. Only the
        # central pending-action dispatcher may set approval_verified after it has
        # atomically claimed the exact tenant/user/session-scoped payload hash.
        if needs_confirmation and not approval_verified:
            await self._write_audit(
                user_id, plugin.name, tool_def.name, arguments,
                status="confirmation_required",
                result_preview="Explicit user confirmation is required.",
                duration_ms=None,
                tenant_id=tenant_id,
            )
            raise PermissionError(
                f"This action ({tool_def.name}) requires explicit user confirmation."
            )

        # Execute — inject _user_id so plugins can forward it to integrations service
        logger.info(
            "plugin_dispatch user=%s plugin=%s tool=%s args=%s",
            user_id, plugin.name, tool_def.name, list(arguments.keys()),
        )
        # Rate limit check — raises PermissionError if exceeded
        if not rate_limit_checked:
            from package.app.plugins.ratelimit import rate_limiter
            effective_limit = int(tool_def.rate_limit or 20)
            if tool_def.category == ToolCategory.READ and settings.INTEGRATION_READ_RATE_LIMIT > 0:
                effective_limit = min(effective_limit, settings.INTEGRATION_READ_RATE_LIMIT)
            await rate_limiter.check(
                user_id=user_id,
                plugin_name=plugin.name,
                tool_name=tool_def.name,
                limit=effective_limit,
                tenant_id=tenant_id,
                is_write=tool_def.category in (ToolCategory.WRITE, ToolCategory.DESTRUCTIVE),
            )
        t0 = time.monotonic()
        timeout = tool_def.timeout_seconds or settings.PLUGIN_CALL_TIMEOUT
        try:
            # Forward idempotency only to plugin implementations that explicitly
            # declare the parameter. Existing execute signatures remain compatible.
            import inspect
            execute_parameters = inspect.signature(plugin.execute).parameters
            supports_idempotency = "idempotency_key" in execute_parameters
            execute_kwargs = {"user_id": user_id}
            if "tenant_id" in execute_parameters:
                execute_kwargs["tenant_id"] = tenant_id
            if idempotency_key and supports_idempotency:
                execute_kwargs["idempotency_key"] = idempotency_key
            result = await asyncio.wait_for(
                plugin.execute(tool_def.name, arguments, **execute_kwargs),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            duration_ms = int((time.monotonic() - t0) * 1000)
            await self._write_audit(
                user_id, plugin.name, tool_def.name, arguments,
                status="timeout", result_preview=f"timed out after {timeout}s", duration_ms=duration_ms,
                tenant_id=tenant_id,
            )
            # Update metrics
            key = (plugin.name, tool_def.name)
            if key in self._metrics:
                m = self._metrics[key]
                m.call_count += 1
                m.error_count += 1
                m.last_error = f"timeout after {timeout}s"
            raise TimeoutError(
                f"Tool '{tool_def.name}' timed out after {timeout}s. Please try again."
            )
        except Exception as exc:
            duration_ms = int((time.monotonic() - t0) * 1000)
            await self._write_audit(
                user_id, plugin.name, tool_def.name, arguments,
                status="error", result_preview=str(exc)[:500], duration_ms=duration_ms,
                tenant_id=tenant_id,
            )
            # Update metrics
            key = (plugin.name, tool_def.name)
            if key in self._metrics:
                m = self._metrics[key]
                m.call_count += 1
                m.error_count += 1
                m.last_error = str(exc)[:200]
            raise
        duration_ms = int((time.monotonic() - t0) * 1000)
        # Modern plugin adapters return typed results created where the actual
        # provider response/status is available. Plain strings are only the
        # backward-compatible path for adapters not yet migrated.
        if not isinstance(result, ToolResult):
            result = ToolResult.from_legacy_text(str(result or ""))
        from package.app.plugins.sanitizer import sanitize_tool_result, sanitize_tool_data
        sanitized_text = sanitize_tool_result(result.text, tool_def.name)
        result = ToolResult(
            status=result.status,
            text=sanitized_text,
            data=sanitize_tool_data(result.data, tool_def.name),
            error_code=result.error_code,
            http_status=result.http_status,
            user_message=sanitize_tool_result(result.user_message, tool_def.name) if result.user_message else None,
        )
        outcome = "success" if result.is_ok else result.status
        logger.info(
            "plugin_dispatch_done user=%s tool=%s status=%s result_len=%d duration_ms=%d",
            user_id, tool_def.name, outcome, len(result.text), duration_ms,
        )
        await self._write_audit(
            user_id, plugin.name, tool_def.name, arguments,
            status=outcome, result_preview=result.text[:500], duration_ms=duration_ms,
            tenant_id=tenant_id,
        )
        # Update metrics for typed provider failures as well as raised exceptions.
        key = (plugin.name, tool_def.name)
        if key in self._metrics:
            m = self._metrics[key]
            m.call_count += 1
            m.total_latency_ms += duration_ms
            m.last_called_at = time.time()
            if not result.is_ok:
                m.error_count += 1
                m.last_error = (result.error_code or result.status)[:200]
        return result

    def get_tool_metrics(self, plugin_name: str, tool_name: str) -> ToolMetrics:
        """Get metrics for a specific tool."""
        return self._metrics.get((plugin_name, tool_name), ToolMetrics())

    def get_all_metrics(self) -> dict[tuple[str, str], ToolMetrics]:
        """Get metrics for all tools."""
        return self._metrics.copy()

    # ── Manifests ─────────────────────────────────────────────────────────────

    def get_manifests(self) -> list[dict]:
        """Return manifests for all plugins — used by frontend plugin marketplace."""
        return [p.to_manifest() for p in self._plugins.values()]

    def get_manifest(self, plugin_name: str) -> dict | None:
        plugin = self._plugins.get(plugin_name)
        return plugin.to_manifest() if plugin else None

    # ── Audit ─────────────────────────────────────────────────────────────────

    async def _write_audit(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        arguments: dict,
        status: str,
        result_preview: str | None,
        duration_ms: int | None,
        tenant_id: str | None = None,
    ) -> None:
        """Write audit metadata without holding up a provider response.

        Audit writes are best-effort. A database pool wait, tenant lookup, or commit
        must not consume the whole tool execution deadline after the provider has
        already returned. Keep this operation bounded and never turn an audit
        outage into a failed Gmail read.
        """
        timeout_seconds = AUDIT_WRITE_TIMEOUT_SECONDS
        try:
            await asyncio.wait_for(
                self._write_audit_impl(
                    user_id=user_id,
                    plugin_name=plugin_name,
                    tool_name=tool_name,
                    arguments=arguments,
                    status=status,
                    result_preview=result_preview,
                    duration_ms=duration_ms,
                    tenant_id=tenant_id,
                ),
                timeout=timeout_seconds,
            )
        except asyncio.CancelledError:
            # Preserve caller cancellation; only the internal audit timeout is
            # deliberately swallowed.
            raise
        except asyncio.TimeoutError:
            logger.warning(
                "audit_write timed out user=%s tool=%s timeout_seconds=%.2f",
                user_id, tool_name, timeout_seconds,
            )
        except Exception as exc:
            logger.warning(
                "audit_write failed user=%s tool=%s error_type=%s",
                user_id, tool_name, type(exc).__name__,
            )

    async def _write_audit_impl(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        arguments: dict,
        status: str,
        result_preview: str | None,
        duration_ms: int | None,
        tenant_id: str | None = None,
    ) -> None:
        """Perform the database work for one audit record."""
        try:
            from sharedlib.db.database import AsyncSessionLocal
            from sharedlib.db.models import ToolAuditLog, User
            from datetime import datetime, timezone
            async with AsyncSessionLocal() as session:
                owner = await session.execute(select(User.tenant_id).where(User.user_id == user_id))
                canonical_tenant = owner.scalar_one_or_none()
                from sharedlib.tenant_scope import normalize_tenant_id, tenant_matches
                if not canonical_tenant or not tenant_matches(tenant_id, canonical_tenant):
                    logger.warning("audit_write skipped: tenant could not be verified user=%s", user_id)
                    return
                effective_tenant = normalize_tenant_id(canonical_tenant)
                session.add(ToolAuditLog(
                    tenant_id=effective_tenant,
                    user_id=user_id,
                    plugin_name=plugin_name,
                    tool_name=tool_name,
                    arguments_json=_audit_arguments_json(arguments),
                    result_preview=(result_preview or "")[:500],
                    status=status,
                    duration_ms=duration_ms,
                    created_at=datetime.now(timezone.utc),
                ))
                await session.commit()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "audit_write failed user=%s tool=%s error_type=%s",
                user_id, tool_name, type(exc).__name__,
            )

    def get_tool_schemas(self) -> list[dict]:
        """Return MCP-compatible schemas with unique names for MCP clients."""
        name_counts: dict[str, int] = {}
        for _, tool_name in self._tools:
            name_counts[tool_name] = name_counts.get(tool_name, 0) + 1

        schemas = []
        for (plugin_name, tool_name), tool_def in self._tools.items():
            schema = tool_def.to_schema()
            schema["annotations"]["plugin"] = plugin_name
            if name_counts[tool_name] > 1:
                # MCP identifies tools by name, while the registry identifies them
                # by (plugin, name). Qualify only collisions to preserve existing
                # names for unambiguous tools.
                schema["name"] = f"{plugin_name}__{tool_name}"
                schema["annotations"]["registry_tool_name"] = tool_name
            schemas.append(schema)
        return schemas


def _audit_arguments_json(arguments: dict, max_chars: int = 2000) -> str:
    """Redact secrets and body-like content, then bound valid JSON structurally."""
    from package.app.plugins.sanitizer import sanitize_tool_result

    body_fields = {"body", "html_body", "content", "text", "message", "description"}
    secret_fields = {
        "authorization", "password", "passwd", "secret", "token", "api_key",
        "apikey", "client_secret", "access_token", "refresh_token", "id_token",
        "jwt", "private_key", "encryption_key",
    }

    def scrub(value, key=""):
        normalized_key = str(key).casefold().replace("-", "_")
        is_secret_field = (
            normalized_key in secret_fields
            or normalized_key.endswith(("_password", "_passwd", "_secret", "_token", "_api_key", "_private_key"))
        )
        if is_secret_field:
            return "[REDACTED]"
        if normalized_key in body_fields:
            if isinstance(value, str):
                length = len(value)
            else:
                try:
                    length = len(json.dumps(value, default=str, ensure_ascii=False))
                except Exception:
                    length = len(str(value))
            return f"[len={length}]"
        if isinstance(value, dict):
            return {str(k): scrub(v, str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            return sanitize_tool_result(value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        return sanitize_tool_result(str(value))

    safe = scrub(arguments if isinstance(arguments, dict) else {"value": arguments})
    encoded = json.dumps(safe, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(encoded) <= max_chars:
        return encoded

    # Remove fields from the end until the serialized structure fits. This keeps
    # JSON valid, unlike slicing the encoded string.
    if isinstance(safe, dict):
        for key in list(safe.keys())[::-1]:
            safe.pop(key, None)
            safe["_truncated"] = True
            encoded = json.dumps(safe, ensure_ascii=False, separators=(",", ":"), default=str)
            if len(encoded) <= max_chars:
                return encoded
    return json.dumps({"_truncated": True}, separators=(",", ":"))



# ── Singleton ─────────────────────────────────────────────────────────────────

plugin_registry = PluginRegistry()