"""
MCP Tool Schemas — JSON Schema format with annotations and securitySchemes.

Spec (https://developers.openai.com/plugins/build/auth):
  - securitySchemes per tool tells ChatGPT which tools require OAuth vs anonymous
  - noauth: tool is callable anonymously
  - oauth2: tool needs an access token; include scopes
  - get_profile tool with _meta["openai/profile"]: true for multi-account support
"""
from __future__ import annotations

# ── Shared security scheme definitions ───────────────────────────────────────

_NOAUTH   = {"type": "noauth"}
_OAUTH_R  = {"type": "oauth2", "scopes": ["integrations:read"]}
_OAUTH_W  = {"type": "oauth2", "scopes": ["integrations:read", "integrations:write"]}

MCP_TOOLS: list[dict] = [

    # ══════════════════════════════════════════════════════════════════════════
    # PROFILE — authenticated, read-only, multi-account support
    # ══════════════════════════════════════════════════════════════════════════

    {
        "name": "get_profile",
        "title": "Get authenticated profile",
        "description": (
            "Return the profile represented by this request's authenticated credentials. "
            "The opaque id is unique within this app and remains unchanged across "
            "token refresh, reconnection, and display-metadata changes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "outputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Opaque profile identifier, unique within this app.",
                },
                "name":     {"type": "string", "description": "Display name."},
                "email":    {"type": "string", "description": "Email address for display."},
                "nickname": {"type": "string", "description": "Label to distinguish profiles."},
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint":   True,
            "destructiveHint": False,
            "openWorldHint":  False,
        },
        "securitySchemes": [_OAUTH_R],
        "_meta": {"openai/profile": True},
    },

    # ══════════════════════════════════════════════════════════════════════════
    # READ TOOLS — no confirmation, no state change
    # ══════════════════════════════════════════════════════════════════════════

    {
        "name": "search_knowledge_base",
        "title": "Search knowledge base",
        "description": (
            "Use this when the user asks about company policies, HR procedures, "
            "internal documentation, project guidelines, or onboarding steps. "
            "Searches the Nexesis vector knowledge base."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
            },
            "required": ["query"],
        },
        "annotations": {
            "readOnlyHint": True, "destructiveHint": False,
            "openWorldHint": False, "idempotentHint": True,
        },
        "securitySchemes": [_NOAUTH, _OAUTH_R],
    },

    {
        "name": "get_current_datetime",
        "title": "Get current date and time",
        "description": "Return the current UTC date and time.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "annotations": {
            "readOnlyHint": True, "destructiveHint": False,
            "openWorldHint": False, "idempotentHint": True,
        },
        "securitySchemes": [_NOAUTH],
    },

    {
        "name": "calculate",
        "title": "Calculate arithmetic expression",
        "description": "Evaluate a safe arithmetic expression. Supports +, -, *, /, **, % and parentheses.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The arithmetic expression, e.g. '12 * 8 + 4'."},
            },
            "required": ["expression"],
        },
        "annotations": {
            "readOnlyHint": True, "destructiveHint": False,
            "openWorldHint": False, "idempotentHint": True,
        },
        "securitySchemes": [_NOAUTH],
    },

    {
        "name": "get_jira_info",
        "title": "List Jira issues or get a ticket",
        "description": (
            "Use this when the user asks about Jira tickets or a specific issue key like PROJ-123."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query":  {"type": "string", "description": "Natural language query or ticket key."},
                "ticket": {"type": "string", "description": "Specific Jira ticket key, e.g. 'PROJ-123'."},
            },
            "required": ["query"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
    },

    {
        "name": "slack_channels",
        "title": "List Slack channels",
        "description": "Use this when the user asks to list or browse Slack channels in the workspace.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
    },

    {
        "name": "gmail_search",
        "title": "Search Gmail",
        "description": (
            "Use this when the user asks to find or read a specific email. "
            "Returns the full email body. Provide sender and/or subject to narrow the search."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sender":  {"type": "string", "description": "Sender name or email fragment."},
                "subject": {"type": "string", "description": "Subject or topic fragment."},
                "sort":    {"type": "string", "enum": ["latest", "oldest"], "default": "latest"},
            },
            "required": [],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
    },

    {
        "name": "gmail_read_inbox",
        "title": "Read Gmail inbox",
        "description": (
            "Use this when the user asks to check their inbox or see unread emails."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_results": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
            },
            "required": [],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
    },

    # ══════════════════════════════════════════════════════════════════════════
    # WRITE TOOLS — state-changing, require confirmation
    # ══════════════════════════════════════════════════════════════════════════

    {
        "name": "slack_send",
        "title": "Send Slack message",
        "description": (
            "Use this when the user asks to send a message to a Slack channel. "
            "Requires explicit user confirmation of channel and message text before calling."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name including #, e.g. '#general'."},
                "text":    {"type": "string", "description": "Message text to send."},
            },
            "required": ["channel", "text"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_W],
    },

    {
        "name": "gmail_draft",
        "title": "Create Gmail draft",
        "description": (
            "Use this when the user asks to draft or compose an email. "
            "Creates a draft for user review. Always call before gmail_send."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "to":      {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body":    {"type": "string", "description": "Email body text."},
            },
            "required": ["to", "subject", "body"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_W],
    },

    {
        "name": "gmail_send",
        "title": "Send Gmail email",
        "description": (
            "Use this only after the user has explicitly approved a draft from gmail_draft. "
            "Sends immediately and cannot be undone."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "to":      {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body":    {"type": "string", "description": "Email body text."},
            },
            "required": ["to", "subject", "body"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False},
        "securitySchemes": [_OAUTH_W],
    },

    # ══════════════════════════════════════════════════════════════════════════
    # RENDER TOOLS — own the UI resource URI, require prior data tool call
    # ══════════════════════════════════════════════════════════════════════════

    {
        "name": "render_inbox_widget",
        "title": "Render inbox widget",
        "description": (
            "Render the Gmail inbox as a visual card list. "
            "Always call gmail_read_inbox first and pass its result as the emails argument."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "emails": {"type": "array", "items": {"type": "object"},
                           "description": "Email list returned by gmail_read_inbox."},
            },
            "required": ["emails"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
        "_meta": {
            "ui": {"resourceUri": "ui://inbox_widget"},
            "openai/toolInvocation/invoking": "Loading inbox…",
            "openai/toolInvocation/invoked":  "Inbox loaded.",
        },
    },

    {
        "name": "render_issues_widget",
        "title": "Render issues widget",
        "description": (
            "Render Jira issues as a visual card list. "
            "Always call get_jira_info first and pass its structuredContent here."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "items":  {"type": "array", "items": {"type": "object"}},
            },
            "required": ["items"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_R],
        "_meta": {
            "ui": {"resourceUri": "ui://issues_widget"},
            "openai/toolInvocation/invoking": "Loading issues…",
            "openai/toolInvocation/invoked":  "Issues loaded.",
        },
    },

    {
        "name": "render_draft_widget",
        "title": "Render draft approval widget",
        "description": (
            "Render a Gmail draft for visual review with Send and Cancel buttons. "
            "Always call gmail_draft first and pass its to, subject, and body here."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "to":      {"type": "string"},
                "subject": {"type": "string"},
                "body":    {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
        "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
        "securitySchemes": [_OAUTH_W],
        "_meta": {
            "ui": {"resourceUri": "ui://draft_widget"},
            "openai/toolInvocation/invoking": "Preparing draft…",
            "openai/toolInvocation/invoked":  "Draft ready for review.",
        },
    },
]
