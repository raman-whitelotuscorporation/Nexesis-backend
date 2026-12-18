"""
Base Plugin Interface — Whitelotus AI

Every plugin implements this abstract class.
This gives the agent a uniform interface regardless of which
external system being accessed (Email, Jira, Slack, Teams, Google Drive, Google Calendar).

Architecture (from ChatGPT answer §21):
  class BasePlugin(ABC):
      name → str
      get_tools() → list
      health_check() → bool

Plugin categories:
  READ        — auto-execute, no confirmation needed
  WRITE       — may require user confirmation
  DESTRUCTIVE — strong confirmation / restricted
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ToolCategory(str, Enum):
    READ        = "READ"
    WRITE       = "WRITE"
    DESTRUCTIVE = "DESTRUCTIVE"
    UTILITY     = "UTILITY"


@dataclass
class ToolDefinition:
    """
    Describes one operation a plugin exposes to the agent.
    Mirrors the MCP tool schema format.
    """
    name:                  str
    description:           str
    category:              ToolCategory
    params:                dict = field(default_factory=dict)   # JSON Schema properties
    required_params:       list[str] = field(default_factory=list)
    requires_confirmation: bool = False
    requires_auth:         bool = True
    rate_limit:            int  = 20   # max requests per minute per user
    timeout_seconds:       int  = 30   # per-call timeout; 0 = use global default
    # Optional machine-readable metadata for capability planning. These fields
    # are consumed by the backend catalog; the existing MCP schema stays stable.
    result_schema:         dict | None = None
    consumes:              list[str] = field(default_factory=list)
    produces:              list[str] = field(default_factory=list)
    supports_pagination:   bool | None = None
    # Declarative capability metadata. Plugin authors define these alongside the
    # JSON Schema instead of maintaining a separate provider/tool-name lookup table.
    entity_params:         dict[str, str] = field(default_factory=dict)
    entity_id_fields:      dict[str, list[str]] = field(default_factory=dict)
    # READ tools declare how they find entities; mutation tools declare which
    # provider result fields populate companion context and which READ must run
    # immediately before staging a destructive action.
    entity_lookup_params:  dict[str, str] = field(default_factory=dict)
    entity_context_params: dict[str, dict[str, str]] = field(default_factory=dict)
    preflight_read:        dict[str, Any] = field(default_factory=dict)
    sensitive_params:      list[str] = field(default_factory=list)
    # Sensitive values sourced from provider READ results can be staged into a
    # frozen approval payload for exact human review. Document-derived values
    # remain disallowed by the provenance guard.
    reviewable_result_params: list[str] = field(default_factory=list)
    binding_allowlist:     list[str] = field(default_factory=list)
    # Optional resource-operation contract for semantic validation. Leave empty for
    # non-CRUD actions; create/update/delete capabilities declare their resource type.
    operation_kind:        str = ""  # create | update | delete
    operation_resource:    str = ""

    def to_schema(self) -> dict:
        """Return MCP-compatible JSON Schema dict."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": self.params,
                "required": self.required_params,
            },
            "annotations": {
                "category": self.category.value,
                "readOnlyHint": self.category == ToolCategory.READ,
                "requiresConfirmation": self.requires_confirmation,
                "requiresAuth": self.requires_auth,
            },
        }


class BasePlugin(ABC):
    """
    Abstract base class for all Nexesis plugins.

    Every plugin must implement:
      name          — unique identifier, e.g. "email", "jira"
      display_name  — human-readable name
      description   — what this plugin does
      get_tools()   — list of ToolDefinition objects
      execute()     — run a named tool with given arguments
      health_check() — verify the plugin is configured and reachable
    """

    # ── Identity ──────────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique plugin identifier, e.g. 'email', 'jira'."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name shown in the UI."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """What this plugin does — shown in the plugin marketplace."""
        ...

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def auth_type(self) -> str:
        """'oauth2', 'api_token', or 'none'."""
        return "api_token"

    @property
    def env_vars(self) -> list[str]:
        """Environment variables required to configure this plugin."""
        return []

    @property
    def requires_connection(self) -> bool:
        """False for in-platform plugins that have no per-user OAuth connection."""
        return True

    # ── Tools ─────────────────────────────────────────────────────────────────

    @abstractmethod
    def get_tools(self) -> list[ToolDefinition]:
        """Return all tool definitions this plugin exposes."""
        ...

    def get_tool(self, tool_name: str) -> ToolDefinition | None:
        return next((t for t in self.get_tools() if t.name == tool_name), None)

    def get_read_tools(self) -> list[ToolDefinition]:
        return [t for t in self.get_tools() if t.category == ToolCategory.READ]

    def get_write_tools(self) -> list[ToolDefinition]:
        return [t for t in self.get_tools() if t.category == ToolCategory.WRITE]

    # ── Execution ─────────────────────────────────────────────────────────────

    @abstractmethod
    async def execute(self, tool_name: str, arguments: dict, user_id: str = "") -> Any:
        """
        Execute a named tool with the given arguments.
        Returns a string for legacy compatibility or a typed ToolResult for status/data.
        user_id is forwarded to the integrations service for per-user token resolution.
        Raises PermissionError if plugin is not configured.
        Raises ValueError if tool_name is unknown.
        """
        ...

    # ── Health ────────────────────────────────────────────────────────────────

    def is_configured(self) -> bool:
        """
        Return True if all required env_vars are set and non-empty.
        Used by the health-check loop to skip unconfigured plugins silently.
        """
        import os
        return all(bool(os.getenv(v)) for v in self.env_vars)

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the plugin is configured and reachable."""
        ...

    # ── Manifest ──────────────────────────────────────────────────────────────

    def to_manifest(self) -> dict:
        """
        Return a plugin manifest dict (§13 Plugin Manifest).
        Used by the plugin registry and frontend plugin marketplace.
        """
        return {
            "name":         self.name,
            "display_name": self.display_name,
            "version":      self.version,
            "description":  self.description,
            "auth_type":    self.auth_type,
            "env_vars":     self.env_vars,
            "tools":        [t.name for t in self.get_tools()],
            "read_tools":   [t.name for t in self.get_read_tools()],
            "write_tools":  [t.name for t in self.get_write_tools()],
        }

    def __repr__(self) -> str:
        return f"<Plugin name={self.name} tools={len(self.get_tools())}>"
