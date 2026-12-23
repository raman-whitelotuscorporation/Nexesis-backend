"""Slack Plugin — Nexesis"""
from __future__ import annotations
import re
import httpx
from sharedlib.http_client import scoped_request_client
import logging
from package.app.plugins.base import BasePlugin, ToolDefinition, ToolCategory
from package.app.plugins.tool_result import ToolResult
from package.app.settings import settings

logger = logging.getLogger(__name__)
_BASE = f"{settings.INTEGRATIONS_SERVICE_URL}/api/integrations-svc"

# Matches "show/read/get/latest [messages in] #channel", "what was said in #x",
# "messages in #x", "latest in #x" — with or without leading #.
# Matches only explicit "list channels" or "show channels".


class SlackPlugin(BasePlugin):

    @property
    def name(self) -> str: return "slack"

    @property
    def display_name(self) -> str: return "Slack"

    @property
    def description(self) -> str:
        return "Read and manage Slack channels and messages."

    @property
    def env_vars(self) -> list[str]:
        return ["SLACK_BOT_TOKEN", "SLACK_DEFAULT_CHANNEL"]

    def get_tools(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(
                name="list_channels",
                description="List available Slack channels in the workspace.",
                category=ToolCategory.READ,
                params={
                    "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 200},
                    "page_token": {"type": "string", "description": "Opaque continuation token from the previous page", "x-pagination-token": True},
                },
                requires_confirmation=False,

                produces=['slack_channel'],),
            ToolDefinition(
                name="get_channel_history",
                description="Get recent messages from a Slack channel. Use for: 'show messages in #general', 'what was said in #dev'.",
                category=ToolCategory.READ,
                params={
                    "channel": {"type": "string", "description": "Channel name or ID, e.g. '#general'"},
                    "limit":   {"type": "integer", "default": 10, "minimum": 1, "maximum": 200, "description": "Number of messages to fetch"},
                    "page_token": {"type": "string", "description": "Opaque continuation token from the previous page", "x-pagination-token": True},
                },
                required_params=["channel"],
                requires_confirmation=False,

                entity_params={'channel': 'slack_channel'},
                entity_id_fields={'channel': ['id', 'channel_id', 'name']},
                produces=['slack_message', 'slack_channel'],),
            ToolDefinition(
                name="search_messages",
                description=(
                    "Search Slack messages by text. Uses the Slack Search API when permitted; otherwise scans "
                    "up to the configured number of recent channels (10 by default) and recent messages per "
                    "channel (50 by default). The response states the actual scan scope and completeness limits. "
                    "Note: date (after:/before:) and author (from:) operators are only reliable with the Slack Search API; "
                    "the bounded fallback scan ignores them and matches on plain text terms only."
                ),
                category=ToolCategory.READ,
                params={
                    "query": {"type": "string", "description": "Message search terms or Slack search syntax"},
                    "limit": {"type": "integer", "default": 20, "minimum": 1, "maximum": 100},
                    "page_token": {"type": "string", "description": "Opaque continuation token from the previous page", "x-pagination-token": True},
                    "count_only": {"type": "boolean", "default": False, "description": "Count matching Slack messages; bounded fallback scans are reported as lower bounds when incomplete"},
                },
                required_params=["query"],
                requires_confirmation=False,

                produces=['slack_message'], entity_lookup_params={"slack_message": "query"}),
            ToolDefinition(
                name="get_thread_replies",
                description="Read a paginated Slack message thread (maximum 15 replies per request). Channel threads require a Slack user token with channels:history (public) or groups:history (private); the current bot-token connection may not support this API.",
                category=ToolCategory.READ,
                params={
                    "channel_id": {"type": "string", "description": "Slack channel ID containing the thread"},
                    "thread_ts": {"type": "string", "description": "Timestamp of the parent message"},
                    "limit": {"type": "integer", "default": 15, "minimum": 1, "maximum": 15},
                    "page_token": {"type": "string", "description": "Opaque continuation token from the previous page", "x-pagination-token": True},
                },
                required_params=["channel_id", "thread_ts"],
                requires_confirmation=False,
                rate_limit=1,  # Slack conversations.replies is Tier 3 (≤1 req/min per channel); 429s are returned as a clear ToolResult error.

                entity_params={'channel_id': 'slack_channel', 'thread_ts': 'slack_message'},
                entity_id_fields={'channel_id': ['id', 'channel_id'], 'thread_ts': ['ts', 'thread_ts', 'message_id']},
                produces=['slack_message', 'slack_channel'],),
            ToolDefinition(
                name="get_user",
                description="Read a Slack user profile by Slack user ID. Requires the users:read OAuth scope.",
                category=ToolCategory.READ,
                params={"user_id": {"type": "string", "description": "Slack user ID"}},
                required_params=["user_id"],
                requires_confirmation=False,

                entity_params={'user_id': 'slack_user'},
                entity_id_fields={'user_id': ['id', 'user_id']},
                produces=['slack_user'],),
            ToolDefinition(
                name="get_channel_info",
                description="Read Slack channel topic, purpose, privacy and member count. Requires channels:read and groups:read OAuth scopes.",
                category=ToolCategory.READ,
                params={"channel_id": {"type": "string", "description": "Slack channel ID"}},
                required_params=["channel_id"],
                requires_confirmation=False,

                entity_params={'channel_id': 'slack_channel'},
                entity_id_fields={'channel_id': ['id', 'channel_id']},
                produces=['slack_channel'],),
            ToolDefinition(
                name="send_message",
                description=(
                    "Send a message to a Slack channel. "
                    "Use for: 'send hello to #general', 'notify #dev about deployment'."
                ),
                category=ToolCategory.WRITE,
                params={
                    "channel": {"type": "string", "description": "Channel name including #, e.g. '#general'", "x-allow-user-supplied-identifier": True},
                    "text":    {"type": "string", "description": "Message text to send"},
                },
                required_params=["channel", "text"],
                requires_confirmation=True,
                rate_limit=10,

                entity_params={'channel': 'slack_channel'},
                entity_id_fields={'channel': ['id', 'channel_id', 'name']},
                produces=['slack_message'],
                operation_kind="create",
                operation_resource="slack_message"),
            ToolDefinition(
                name="update_message",
                description=(
                    "Edit a Slack message previously posted by this assistant. "
                    "Slack does not allow editing other people's messages."
                ),
                category=ToolCategory.WRITE,
                params={
                    "channel": {"type": "string", "description": "Channel the message is in, e.g. '#general' or a channel id"},
                    "ts":      {"type": "string", "description": "Message timestamp (ts) from a history or search result"},
                    "text":    {"type": "string", "description": "The complete new message text"},
                },
                required_params=["channel", "ts", "text"],
                requires_confirmation=True,
                rate_limit=10,

                entity_params={'channel': 'slack_channel', 'ts': 'slack_message'},
                entity_id_fields={'channel': ['id', 'channel_id', 'name'], 'ts': ['ts', 'thread_ts', 'message_id']},
                produces=['slack_message'],
                operation_kind="update",
                operation_resource="slack_message"),
            ToolDefinition(
                name="delete_message",
                description=(
                    "Delete a Slack message previously posted by this assistant. "
                    "Slack does not allow deleting other people's messages."
                ),
                category=ToolCategory.DESTRUCTIVE,
                params={
                    "channel": {"type": "string", "description": "Channel the message is in, e.g. '#general' or a channel id"},
                    "ts":      {"type": "string", "description": "Message timestamp (ts) from a history or search result"},
                },
                required_params=["channel", "ts"],
                requires_confirmation=True,
                rate_limit=10,

                entity_params={'channel': 'slack_channel', 'ts': 'slack_message'},
                entity_id_fields={'channel': ['id', 'channel_id', 'name'], 'ts': ['ts', 'thread_ts', 'message_id']},
                operation_kind="delete",
                operation_resource="slack_message"),
        ]

    def _parse_json_body(self, r: "httpx.Response", tool_name: str) -> "tuple[dict, ToolResult | None]":
        """Return (body_dict, None) on success, or ({}, error_ToolResult) when a 200 response is not JSON."""
        if r.headers.get("content-type", "").startswith("application/json"):
            try:
                return r.json(), None
            except Exception:
                pass
        if r.status_code == 200:
            logger.warning("slack %s: 200 response is not valid JSON", tool_name)
            err = ToolResult("error", "Slack returned an unreadable response.",
                             error_code="provider_error", user_message="Slack returned an unreadable response.")
            return {}, err
        return {}, None

    def _slack_http_failure(self, status: int, body: dict, channel: str = "") -> ToolResult:
        """Map integrations-service HTTP errors to user-facing ToolResults."""
        if status == 401:
            detail = str(body.get("detail", "")).casefold()
            if "not connected" in detail or "not connected" in str(body.get("message", "")).casefold():
                return ToolResult.from_http_status(401, "Slack is not connected for this account. Connect Slack from the Plugins page.")
            return ToolResult.from_http_status(401, "Slack authorization has expired. Please reconnect Slack from the Plugins page.")
        if status == 403:
            ch = channel or "the channel"
            return ToolResult.from_http_status(403, f"The bot is not in {ch}. Please invite it first, then retry.")
        if status == 429:
            detail = body.get("detail", "")
            m = re.search(r"(\d+)\s+second", str(detail))
            secs = m.group(1) if m else "a moment"
            return ToolResult.from_http_status(429, f"Slack is rate limiting; try again in {secs} seconds.")
        if status == 404:
            detail = str(body.get("detail", "")).casefold()
            if "user" in detail:
                return ToolResult.from_http_status(404, "The requested Slack user was not found.")
            if "thread" in detail:
                return ToolResult.from_http_status(404, "The requested Slack thread was not found.")
            ch = channel or "the channel"
            return ToolResult.from_http_status(404, f"Slack channel not found: {ch}.")
        if status == 400:
            detail = str(body.get("detail", ""))
            if "not configured" in detail.lower() or "not connected" in detail.lower():
                return ToolResult.from_http_status(400, "Slack is not connected. Please connect it from the Plugins page.")
        return ToolResult.from_http_status(status, f"Slack error: HTTP {status}")

    async def execute(self, tool_name: str, arguments: dict, user_id: str = "") -> str:
        headers = {
            "X-User-Id": user_id,
            "X-Internal-Secret": settings.INTERNAL_SECRET,
        } if user_id else {}
        channel_arg = arguments.get("channel", "")
        try:
            async with scoped_request_client(timeout=10.0) as c:
                if tool_name == "list_channels":
                    r = await c.get(f"{_BASE}/slack/channels/page", headers=headers, params={
                        "limit": arguments.get("limit", 20), "page_token": arguments.get("page_token", "")
                    })
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body)
                    payload = body
                    if payload.get("capability_not_available"):
                        message = f"Capability unavailable: {payload.get('reason', 'Slack channel listing is unavailable.')}"
                        return ToolResult("capability_not_available", message, data=payload, error_code="capability_not_available", user_message=message)
                    channels = payload.get("items", [])
                    lines = [f"#{ch.get('name', '')}" for ch in channels]
                    return ToolResult.success(self._format_page(payload, "Slack channels", lines), data=payload)

                elif tool_name == "get_channel_history":
                    if not channel_arg:
                        return ToolResult("error", "Please specify a channel name.", error_code="invalid_arguments", user_message="Please specify a channel name.")
                    limit = arguments.get("limit", 10)
                    r = await c.get(
                        f"{_BASE}/slack/history/page",
                        params={"channel": channel_arg, "limit": limit, "page_token": arguments.get("page_token", "")},
                        headers=headers,
                    )
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body, channel_arg)
                    payload = body
                    if payload.get("capability_not_available"):
                        message = f"Capability unavailable: {payload.get('reason', 'Slack history is unavailable.')}"
                        return ToolResult("capability_not_available", message, data=payload, error_code="capability_not_available", user_message=message)
                    msgs = payload.get("items", [])
                    for m in msgs:
                        m.setdefault("channel_id", channel_arg)
                    lines = [
                        f"[{m.get('ts_fmt') or m.get('ts', '')}] "
                        f"{m.get('display_name') or m.get('user', '')}: {m.get('text', '')}"
                        for m in msgs
                    ]
                    return ToolResult.success(self._format_page(payload, f"Slack messages in {channel_arg}", lines), data=payload)

                elif tool_name == "search_messages":
                    r = await c.get(f"{_BASE}/slack/search/page", headers=headers, params={
                        "query": arguments.get("query", ""), "limit": arguments.get("limit", 20),
                        "page_token": arguments.get("page_token", ""),
                        "count_only": bool(arguments.get("count_only", False)),
                    })
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body)
                    payload = body
                    if payload.get("capability_not_available"):
                        message = f"Capability unavailable: {payload.get('reason', 'Slack message search is unavailable.')}"
                        if payload.get("completeness_note"):
                            message += " " + str(payload["completeness_note"])
                        if payload.get("limits_applied"):
                            message += f" Search scope / limits: {payload['limits_applied']}"
                        return ToolResult("capability_not_available", message, data=payload, error_code="capability_not_available", user_message=message)
                    if payload.get("count_only"):
                        count = int(payload.get("count") or 0)
                        complete = bool(payload.get("count_complete"))
                        message = f"{'Exactly' if complete else 'At least'} {count} Slack message(s) matched the query."
                        if payload.get("completeness_note"):
                            message += " " + str(payload["completeness_note"])
                        if payload.get("limits_applied"):
                            message += f" Search scope / limits: {payload['limits_applied']}"
                        return ToolResult.success(message, data=payload)
                    items = payload.get("items", [])
                    lines = [
                        f"#{m.get('channel_name', '')} [{m.get('ts_fmt') or m.get('ts', '')}] "
                        f"{m.get('display_name') or m.get('user', '')}: {m.get('text', '')}"
                        for m in items
                    ]
                    if not items:
                        lines.append("No Slack messages matched the query within the stated search scope.")
                    if payload.get("completeness_note"):
                        lines.append(payload["completeness_note"])
                    if payload.get("limits_applied"):
                        lines.append(f"Search scope / limits: {payload['limits_applied']}")
                    return ToolResult.success(self._format_page(payload, "Slack message search", lines), data=payload)

                elif tool_name == "get_thread_replies":
                    params = {
                        "channel_id": arguments.get("channel_id", ""),
                        "thread_ts": arguments.get("thread_ts", ""),
                        "limit": arguments.get("limit", 50),
                        "page_token": arguments.get("page_token", ""),
                    }
                    r = await c.get(f"{_BASE}/slack/thread-replies/page", headers=headers, params=params)
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body)
                    payload = body
                    if payload.get("capability_not_available"):
                        message = f"Capability unavailable: {payload.get('reason', 'Slack thread replies are unavailable.')}"
                        return ToolResult("capability_not_available", message, data=payload, error_code="capability_not_available", user_message=message)
                    items = payload.get("items", [])
                    _thread_channel = arguments.get("channel_id", "")
                    for m in items:
                        m.setdefault("channel_id", _thread_channel)
                    lines = [
                        f"[{m.get('ts_fmt') or m.get('ts', '')}] {m.get('display_name') or m.get('user', '')}: {m.get('text', '')}"
                        for m in items
                    ]
                    if not lines:
                        lines.append("No replies were returned for this Slack thread.")
                    return ToolResult.success(self._format_page(payload, "Slack thread replies", lines), data=payload)

                elif tool_name == "get_user":
                    r = await c.get(f"{_BASE}/slack/user", headers=headers, params={"user_id": arguments.get("user_id", "")})
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body)
                    if body.get("capability_not_available"):
                        message = f"Capability unavailable: {body.get('reason', 'Slack user lookup is unavailable.')}"
                        return ToolResult("capability_not_available", message, data=body, error_code="capability_not_available", user_message=message)
                    user = body or {}
                    message = (
                        f"Slack user {user.get('display_name') or user.get('real_name') or user.get('name') or user.get('id', '')}: "
                        f"ID {user.get('id', '')}; title {user.get('title') or 'not provided'}; "
                        f"bot={bool(user.get('is_bot'))}; deactivated={bool(user.get('deleted'))}."
                    )
                    return ToolResult.success(message, data=user)

                elif tool_name == "get_channel_info":
                    r = await c.get(f"{_BASE}/slack/channel-info", headers=headers, params={"channel_id": arguments.get("channel_id", "")})
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body)
                    if body.get("capability_not_available"):
                        message = f"Capability unavailable: {body.get('reason', 'Slack channel information is unavailable.')}"
                        return ToolResult("capability_not_available", message, data=body, error_code="capability_not_available", user_message=message)
                    channel = body or {}
                    message = (
                        f"Slack channel #{channel.get('name') or channel.get('id', '')}: "
                        f"{channel.get('member_count') if channel.get('member_count') is not None else 'unknown'} members; "
                        f"topic: {channel.get('topic') or 'not set'}; "
                        f"purpose: {channel.get('purpose') or 'not set'}; "
                        f"private={bool(channel.get('is_private'))}; archived={bool(channel.get('is_archived'))}."
                    )
                    return ToolResult.success(message, data=channel)

                elif tool_name == "send_message":
                    r = await c.post(
                        f"{_BASE}/slack/message",
                        json={"channel": channel_arg, "text": arguments.get("text", "")},
                        headers=headers,
                    )
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body, channel_arg)
                    return ToolResult.success(f"Message sent to {channel_arg} ✓", data={"channel": channel_arg, "sent": True})

                elif tool_name in {"update_message", "delete_message"}:
                    if tool_name == "update_message":
                        r = await c.patch(
                            f"{_BASE}/slack/message",
                            json={"channel": channel_arg, "ts": arguments.get("ts", ""), "text": arguments.get("text", "")},
                            headers=headers,
                        )
                    else:
                        r = await c.delete(
                            f"{_BASE}/slack/message",
                            params={"channel": channel_arg, "ts": arguments.get("ts", "")},
                            headers=headers,
                        )
                    body, json_err = self._parse_json_body(r, tool_name)
                    if json_err: return json_err
                    if r.status_code != 200:
                        return self._slack_http_failure(r.status_code, body, channel_arg)
                    if body.get("capability_not_available"):
                        message = str(body.get("reason") or "Slack does not allow this operation on that message.")
                        return ToolResult("capability_not_available", message, data=body, error_code="capability_not_available", user_message=message)
                    done = "updated" if tool_name == "update_message" else "deleted"
                    return ToolResult.success(f"Message in {channel_arg} {done} ✓", data={"channel": channel_arg, "ts": body.get("ts"), done: True})

        except httpx.TimeoutException:
            return ToolResult.timed_out("Slack timed out. Please retry.")
        except Exception as e:
            logger.warning("slack plugin error tool=%s error_type=%s", tool_name, type(e).__name__, exc_info=True)
            return ToolResult("error", "Slack is temporarily unavailable.", error_code="provider_unavailable", user_message="Slack is temporarily unavailable.")
        return ToolResult("error", "Slack is temporarily unavailable.", error_code="unknown_tool", user_message="Slack is temporarily unavailable.")

    @staticmethod
    def _format_page(payload: dict, title: str, lines: list[str]) -> str:
        items = payload.get("items", []) if isinstance(payload, dict) else []
        total = payload.get("total_known") if isinstance(payload, dict) else None
        summary = f"Showing {len(items)} of {total} results." if total is not None else f"Showing {len(items)} results."
        if isinstance(payload, dict) and payload.get("next_page_token"):
            summary += f" More results available; next page token: {payload['next_page_token']}"
        if isinstance(payload, dict) and payload.get("truncated") and not payload.get("next_page_token"):
            summary += " Results are incomplete because a provider scan limit was reached."
        return f"{title}: {summary}" + ("\n" + "\n".join(lines) if lines else "")

    async def health_check(self) -> bool:
        try:
            from package.app.settings import settings as _s
            headers = {"X-Internal-Secret": _s.INTERNAL_SECRET}
            async with scoped_request_client(timeout=4.0) as c:
                r = await c.get(f"{_BASE}/slack/channels/page", headers=headers, params={"limit": 1})
                return r.status_code not in (400, 401, 403, 502)
        except Exception:
            return False
