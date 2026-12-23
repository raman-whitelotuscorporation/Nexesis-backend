"""Slack Web API client with channel resolution, typed errors, and auto-join."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from sharedlib.http_client import SLACK_CLIENT, pooled_request_client
from package.app.settings import settings
from package.app.models.provider_capabilities import CapabilityNotAvailable, clamp_limit, page_result

logger = logging.getLogger(__name__)
_BASE = "https://slack.com/api"

# ── Typed Slack errors ────────────────────────────────────────────────────────

class SlackAuthError(Exception):
    """invalid_auth / token_revoked / account_inactive → HTTP 401."""

class SlackNotInChannelError(Exception):
    """not_in_channel → HTTP 403. carries channel name for the message."""
    def __init__(self, channel: str) -> None:
        super().__init__(channel)
        self.channel = channel

class SlackRateLimitedError(Exception):
    """ratelimited → HTTP 429. carries Retry-After seconds."""
    def __init__(self, retry_after: int = 1) -> None:
        super().__init__(str(retry_after))
        self.retry_after = retry_after

class SlackChannelNotFoundError(Exception):
    """channel_not_found / no match in conversations.list → HTTP 404."""
    def __init__(self, channel: str) -> None:
        super().__init__(channel)
        self.channel = channel

class SlackUserNotFoundError(Exception):
    """user_not_found → HTTP 404."""
    def __init__(self, user_id: str) -> None:
        super().__init__(user_id)
        self.user_id = user_id


# ── Helpers ───────────────────────────────────────────────────────────────────

_CHANNEL_ID_RE = re.compile(r"^[CGDW][A-Z0-9]{8,}$")

_AUTH_ERRORS = {"invalid_auth", "token_revoked", "account_inactive", "not_authed"}


def _headers(token: str = "") -> dict:
    # Never fall back to the shared bot token here. Token resolution and
    # authorization are the handler's responsibility. An empty token must
    # be rejected by the handler before reaching any client function.
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _retry_after_seconds(response: httpx.Response) -> int:
    """Parse Retry-After defensively: it may be missing or an HTTP-date, not an int."""
    headers = getattr(response, "headers", None) or {}
    try:
        return max(1, int(str(headers.get("Retry-After", "1")).strip()))
    except (TypeError, ValueError):
        return 1


def _check_slack_body(response: httpx.Response, capability: str) -> dict:
    """Read JSON body, raise typed errors before raise_for_status.

    Slack returns 200 for most errors (including rate limits in some endpoints)
    but also uses real HTTP status codes. We always parse the body first so
    Retry-After is available before we raise.
    """
    # Slack 429 comes with a Retry-After header; parse body if possible.
    retry_after = _retry_after_seconds(response)
    if response.status_code == 429:
        raise SlackRateLimitedError(retry_after)

    # For non-200 HTTP errors that have no JSON body, raise_for_status is fine.
    try:
        data = response.json()
    except Exception:
        response.raise_for_status()
        return {}

    if response.status_code >= 400:
        response.raise_for_status()

    if not data.get("ok"):
        code = str(data.get("error", "unknown_error"))
        if code in _AUTH_ERRORS:
            raise SlackAuthError(code)
        if code == "ratelimited":
            raise SlackRateLimitedError(retry_after)
        if code == "not_in_channel":
            raise SlackNotInChannelError("")  # caller fills channel name
        if code == "channel_not_found":
            raise SlackChannelNotFoundError("")  # caller fills channel name
        if code == "user_not_found":
            raise SlackUserNotFoundError("")  # caller maps to a safe 404
        if code in {"missing_scope", "not_allowed_token_type", "method_not_supported_for_channel_type"}:
            raise CapabilityNotAvailable(capability, f"Slack API rejected this operation: {code}")
        raise RuntimeError(f"Slack API error: {code}")

    return data


# ── Channel resolution ────────────────────────────────────────────────────────

async def _fetch_all_channels(token: str) -> list[dict]:
    """Fetch all non-archived public+private channels (paginated)."""
    channels: list[dict] = []
    cursor = ""
    while True:
        params: dict[str, Any] = {
            "exclude_archived": True,
            "limit": 200,
            "types": "public_channel,private_channel",
        }
        if cursor:
            params["cursor"] = cursor
        async with pooled_request_client(SLACK_CLIENT, timeout=10.0) as client:
            r = await client.get(f"{_BASE}/conversations.list", headers=_headers(token), params=params)
        data = _check_slack_body(r, "resolve_channel")
        channels.extend(data.get("channels", []))
        cursor = (data.get("response_metadata") or {}).get("next_cursor") or ""
        if not cursor:
            break
    return channels


async def resolve_channel(name_or_id: str, token: str, user_id: str = "") -> str:
    """Return a Slack channel ID.

    - An ID (starts with C/G/D/W + alphanumerics) passes through unchanged.
    - A name (with or without leading #) is matched case-insensitively against
      conversations.list, cached per user for 120 s.
    - Raises SlackChannelNotFoundError if nothing matches.
    """
    raw = (name_or_id or "").strip()
    if not raw:
        raise SlackChannelNotFoundError(raw)

    # Already an ID — pass through.
    if _CHANNEL_ID_RE.match(raw):
        return raw

    name = raw.lstrip("#").casefold()

    # Try cache first.
    from package.app.managers.cache import cache_get, cache_set
    cache_key = f"slack:chanmap:{user_id or 'env'}"
    chan_map: dict[str, str] | None = await cache_get(cache_key)

    if chan_map is None:
        channels = await _fetch_all_channels(token)
        chan_map = {ch.get("name", "").casefold(): ch.get("id", "") for ch in channels}
        await cache_set(cache_key, chan_map, ttl=120)

    channel_id = chan_map.get(name, "")
    if not channel_id:
        raise SlackChannelNotFoundError(raw.lstrip("#"))
    return channel_id


# ── User resolution ───────────────────────────────────────────────────────────

async def resolve_user_name(user_id: str, token: str, requester_id: str = "") -> str:
    """Return a display name for a Slack user ID, cached per user for 300 s."""
    if not user_id or not token:
        return user_id or ""
    from package.app.managers.cache import cache_get, cache_set
    cache_key = f"slack:user:{requester_id or 'env'}:{user_id}"
    cached = await cache_get(cache_key)
    if cached and isinstance(cached, dict):
        return str(cached.get("name", user_id))
    try:
        async with pooled_request_client(SLACK_CLIENT, timeout=8.0) as client:
            r = await client.get(
                f"{_BASE}/users.info",
                headers=_headers(token),
                params={"user": user_id},
            )
        data = _check_slack_body(r, "users_info")
        profile = (data.get("user") or {}).get("profile") or {}
        name = (
            profile.get("display_name")
            or profile.get("real_name")
            or (data.get("user") or {}).get("name")
            or user_id
        )
        await cache_set(cache_key, {"name": name}, ttl=300)
        return name
    except Exception:
        return user_id


def _fmt_ts(ts: str) -> str:
    """Convert a Slack timestamp (epoch.microseconds) to UTC date-time string."""
    try:
        epoch = float(ts.split(".")[0])
        return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return ts or ""


# ── Public API ────────────────────────────────────────────────────────────────

async def send_message(channel: str, text: str, token: str = "", user_id: str = "") -> dict:
    channel_id = await resolve_channel(channel, token, user_id)
    async with pooled_request_client(SLACK_CLIENT, timeout=10.0) as client:
        response = await client.post(
            f"{_BASE}/chat.postMessage", headers=_headers(token),
            json={"channel": channel_id, "text": text},
        )
        data = _check_slack_body(response, "send_message")
        return {"ok": True, "channel": channel_id, "ts": data.get("ts")}


_OWN_MESSAGE_ONLY = {
    "cant_update_message", "cant_delete_message", "edit_window_closed", "message_not_found",
    "msg_too_long", "no_text",
}


async def _message_write(method: str, channel: str, ts: str, token: str, user_id: str, capability: str,
                         extra: dict | None = None) -> dict:
    """chat.update / chat.delete; Slack only lets the app change messages it posted itself."""
    channel_id = await resolve_channel(channel, token, user_id)
    ts_value = str(ts or "").strip()
    if not re.fullmatch(r"\d{6,}\.\d{1,9}", ts_value):
        raise ValueError("Slack message ts must look like 1700000000.000100")
    payload = {"channel": channel_id, "ts": ts_value, **(extra or {})}
    async with pooled_request_client(SLACK_CLIENT, timeout=10.0) as client:
        response = await client.post(f"{_BASE}/{method}", headers=_headers(token), json=payload)
        try:
            data = _check_slack_body(response, capability)
        except RuntimeError as exc:
            code = str(exc).rsplit(":", 1)[-1].strip()
            if code in _OWN_MESSAGE_ONLY:
                raise CapabilityNotAvailable(
                    capability,
                    f"Slack refused ({code}): only messages posted by this app can be changed, and only while Slack allows edits.",
                ) from exc
            raise
    return {"ok": True, "channel": channel_id, "ts": data.get("ts") or ts_value}


async def update_message(channel: str, ts: str, text: str, token: str = "", user_id: str = "") -> dict:
    if not str(text or "").strip():
        raise ValueError("Slack message text is required")
    return await _message_write("chat.update", channel, ts, token, user_id, "slack.update_message", {"text": text})


async def delete_message(channel: str, ts: str, token: str = "", user_id: str = "") -> dict:
    return await _message_write("chat.delete", channel, ts, token, user_id, "slack.delete_message")


async def list_channels_page(token: str = "", limit: int = 20, page_token: str = "") -> dict[str, Any]:
    limit = clamp_limit(limit, default=20, maximum=200)
    params: dict[str, Any] = {"exclude_archived": True, "limit": limit, "types": "public_channel,private_channel"}
    if page_token:
        if len(page_token) > 4096:
            raise ValueError("Slack page_token is invalid")
        params["cursor"] = page_token
    async with pooled_request_client(SLACK_CLIENT, timeout=10.0) as client:
        response = await client.get(f"{_BASE}/conversations.list", headers=_headers(token), params=params)
    data = _check_slack_body(response, "list_channels")
    channels = [
        {"id": ch.get("id", ""), "name": ch.get("name", ""), "is_private": ch.get("is_private", False)}
        for ch in data.get("channels", [])
    ]
    meta = data.get("response_metadata") or {}
    next_token = meta.get("next_cursor") or None
    return page_result(channels, total_known=None, next_page_token=next_token,
                       truncated=bool(next_token), limits_applied={"limit": limit})


async def list_channels(token: str = "") -> list[dict]:
    return (await list_channels_page(token=token, limit=20))["items"]


async def get_channel_history_page(
    channel: str, limit: int = 10, token: str = "", page_token: str = "",
    user_id: str = "",
) -> dict[str, Any]:
    limit = clamp_limit(limit, default=10, maximum=200)
    try:
        channel_id = await resolve_channel(channel, token, user_id)
    except SlackChannelNotFoundError:
        raise SlackChannelNotFoundError(channel.lstrip("#"))
    params: dict[str, Any] = {"channel": channel_id, "limit": limit}
    if page_token:
        if len(page_token) > 4096:
            raise ValueError("Slack page_token is invalid")
        params["cursor"] = page_token

    async with pooled_request_client(SLACK_CLIENT, timeout=10.0) as client:
        response = await client.get(f"{_BASE}/conversations.history", headers=_headers(token), params=params)
    try:
        data = _check_slack_body(response, "get_channel_history")
    except SlackNotInChannelError:
        raise SlackNotInChannelError(channel)

    messages = [
        {"text": item.get("text", ""), "ts": item.get("ts"), "user": item.get("user", "")}
        for item in data.get("messages", [])
    ]
    next_token = (data.get("response_metadata") or {}).get("next_cursor") or None
    return page_result(messages, total_known=None, next_page_token=next_token,
                       truncated=bool(next_token), limits_applied={"limit": limit, "channel": channel_id})


async def get_channel_history(channel: str, limit: int = 10, token: str = "", user_id: str = "") -> list[dict]:
    return (await get_channel_history_page(channel, limit, token, user_id=user_id))["items"]


async def _search_api(
    query: str, token: str, limit: int, page_token: str, *, count_only: bool = False,
) -> dict[str, Any]:
    try:
        page = int(page_token or "1")
    except ValueError as exc:
        raise ValueError("Slack search page_token must be a positive page number") from exc
    if page < 1 or page > 100000:
        raise ValueError("Slack search page_token is outside the supported range")
    async with pooled_request_client(SLACK_CLIENT, timeout=15.0) as client:
        response = await client.get(
            f"{_BASE}/search.messages", headers=_headers(token),
            params={"query": query, "count": limit, "page": page, "sort": "timestamp", "sort_dir": "desc"},
        )
    data = _check_slack_body(response, "search_messages")
    message_block = data.get("messages") or {}
    matches = message_block.get("matches") or []
    total = message_block.get("total")
    pagination = message_block.get("pagination") or {}
    page_count = pagination.get("page_count")
    has_more = bool(isinstance(page_count, int) and page < page_count)
    items = [
        {"channel_id": (item.get("channel") or {}).get("id", ""),
         "channel_name": (item.get("channel") or {}).get("name", ""),
         "user": item.get("user_name", item.get("user", "")),
         "text": item.get("text", ""), "ts": item.get("ts", ""), "permalink": item.get("permalink", "")}
        for item in matches
    ]
    exact_count = total if isinstance(total, int) else None
    count_value = exact_count if exact_count is not None else len(items)
    count_complete = exact_count is not None
    return page_result(items if not count_only else [], total_known=exact_count if not count_only or count_complete else None,
                       count=count_value if count_only else None, count_complete=count_complete if count_only else None,
                       count_only=count_only,
                       next_page_token=(str(page + 1) if has_more else None) if not count_only else None,
                       truncated=(has_more if not count_only else not count_complete),
                       search_method="slack.search.messages",
                       limits_applied={"search_api": "Slack Search API", "results_per_page": limit, "page": page},
                       completeness_note=(
                           "Native Slack Search API results are limited to content searchable by this connected account; "
                           "Slack indexing, retention, and the requested page size apply."
                           if count_complete or not count_only else
                           f"At least {count_value} matching message(s) were found, but the API did not provide an exact total."
                       ))


async def _bounded_history_search(
    query: str, token: str, limit: int, *, page_token: str = "", max_channels: int = 10,
    per_channel_limit: int = 50, user_id: str = "", count_only: bool = False,
) -> dict[str, Any]:
    """Fallback search with explicit scan bounds; this is never presented as complete."""
    channel_page = await list_channels_page(token=token, limit=max_channels)
    channels = channel_page["items"]
    terms = [term.casefold() for term in re.findall(r"[\w@.-]+", query) if term]
    if not terms:
        raise ValueError("Slack search query must contain searchable terms")
    raw_offset = page_token.removeprefix("scan:") if page_token else "0"
    try:
        offset = int(raw_offset)
    except ValueError as exc:
        raise ValueError("Slack fallback page_token must be a scan:<offset> cursor") from exc
    if offset < 0 or offset > 100000:
        raise ValueError("Slack fallback page_token is outside the supported range")
    matched: list[dict] = []
    scanned_messages = 0
    channels_scanned = 0
    history_scan_truncated = False
    match_cap_reached = False
    for channel in channels:
        history_page = await get_channel_history_page(
            channel.get("id") or channel.get("name", ""), per_channel_limit, token, user_id=user_id,
        )
        channels_scanned += 1
        scanned_messages += len(history_page["items"])
        history_scan_truncated = history_scan_truncated or bool(
            history_page.get("truncated") or history_page.get("next_page_token")
        )
        for message in history_page["items"]:
            text = str(message.get("text", ""))
            folded = text.casefold()
            if all(term in folded for term in terms):
                matched.append({**message, "channel_id": channel.get("id", ""),
                                "channel_name": channel.get("name", ""), "search_method": "bounded_history_scan"})
        if not count_only and len(matched) >= offset + limit:
            match_cap_reached = True
            break
    scan_incomplete = bool(
        channel_page.get("truncated")
        or history_scan_truncated
        or match_cap_reached
    )
    items = [] if count_only else matched[offset:offset + limit]
    known_more = offset + len(items) < len(matched)
    next_offset = offset + len(items)
    next_token = f"scan:{next_offset}" if items and (known_more or scan_incomplete) else None
    count_complete = not scan_incomplete
    match_count = len(matched)
    return page_result(
        items, total_known=match_count if count_only and count_complete else None,
        next_page_token=next_token,
        truncated=bool(scan_incomplete if count_only else (known_more or scan_incomplete)),
        count=match_count if count_only else None,
        count_complete=count_complete if count_only else None,
        count_only=count_only,
        search_method="bounded_history_scan",
        limits_applied={"max_channels": max_channels, "messages_per_channel": per_channel_limit,
                        "channels_scanned": channels_scanned, "messages_scanned": scanned_messages,
                        "results_per_page": limit},
        completeness_note=(
            f"At least {match_count} matching message(s) were found. Bounded recent-history scan checked {channels_scanned} channel(s) and "
            f"{scanned_messages} message(s), with at most {max_channels} channel(s) and "
            f"{per_channel_limit} recent message(s) per channel. Results may omit older messages, "
            "additional channels, or later matches."
            if scan_incomplete else
            f"Checked all messages returned from {channels_scanned} accessible channel(s) within the "
            f"{max_channels}-channel and {per_channel_limit}-message-per-channel bounds; this does not "
            "establish that no matching messages exist outside that recent-history scope."
        ),
    )


async def search_messages_page(
    query: str, token: str = "", limit: int = 20, page_token: str = "", *,
    max_channels: int | None = None, per_channel_limit: int | None = None, user_id: str = "",
    count_only: bool = False,
) -> dict[str, Any]:
    limit = clamp_limit(limit, default=20, maximum=100)
    max_channels = clamp_limit(
        max_channels if max_channels is not None else settings.SLACK_SEARCH_MAX_CHANNELS,
        default=10,
        maximum=20,
    )
    per_channel_limit = clamp_limit(
        per_channel_limit if per_channel_limit is not None else settings.SLACK_SEARCH_MESSAGES_PER_CHANNEL,
        default=50,
        maximum=100,
    )
    if not query or not query.strip():
        raise ValueError("Slack search query is required")
    if page_token.startswith("scan:"):
        return await _bounded_history_search(
            query.strip(), token, limit, page_token=page_token,
            max_channels=clamp_limit(max_channels, default=10, maximum=20),
            per_channel_limit=clamp_limit(per_channel_limit, default=50, maximum=100),
            user_id=user_id, count_only=count_only,
        )
    try:
        return await _search_api(query.strip(), token, limit, page_token, count_only=count_only)
    except CapabilityNotAvailable as exc:
        if exc.reason.find("missing_scope") < 0 and exc.reason.find("not_allowed_token_type") < 0:
            raise
        try:
            return await _bounded_history_search(
                query.strip(), token, limit, page_token=page_token,
                max_channels=clamp_limit(max_channels, default=10, maximum=20),
                per_channel_limit=clamp_limit(per_channel_limit, default=50, maximum=100),
                user_id=user_id, count_only=count_only,
            )
        except CapabilityNotAvailable as fallback_exc:
            raise CapabilityNotAvailable(
                "search_messages",
                f"Native search scope is unavailable and bounded history scanning is also unavailable: {fallback_exc.reason}",
            ) from fallback_exc


async def search_messages(query: str, token: str = "", limit: int = 20) -> list[dict]:
    """Legacy search surface retained as a list; page endpoint exposes metadata."""
    return (await search_messages_page(query=query, token=token, limit=limit))["items"]


async def get_thread_replies_page(
    channel_id: str, thread_ts: str, token: str, limit: int = 50, page_token: str = "",
) -> dict[str, Any]:
    """Read a Slack thread with the standard opaque-cursor page contract."""
    if not channel_id or len(channel_id) > 256 or not thread_ts or len(thread_ts) > 64:
        raise ValueError("channel_id and thread_ts are required")
    limit = clamp_limit(limit, default=15, maximum=15)
    params: dict[str, Any] = {"channel": channel_id, "ts": thread_ts, "limit": limit}
    if page_token:
        if len(page_token) > 4096:
            raise ValueError("Slack page_token is invalid")
        params["cursor"] = page_token
    async with pooled_request_client(SLACK_CLIENT, timeout=12.0) as client:
        response = await client.get(f"{_BASE}/conversations.replies", headers=_headers(token), params=params)
    data = _check_slack_body(response, "get_thread_replies")
    messages = [
        {
            "ts": str(message.get("ts") or ""),
            "thread_ts": str(message.get("thread_ts") or thread_ts),
            "user": str(message.get("user") or ""),
            "text": str(message.get("text") or ""),
            "reply_count": message.get("reply_count"),
            "files": [
                {"id": str(file.get("id") or ""), "name": str(file.get("name") or "")}
                for file in (message.get("files") or []) if isinstance(file, dict)
            ],
        }
        for message in (data.get("messages") or []) if isinstance(message, dict)
    ]
    cursor = (data.get("response_metadata") or {}).get("next_cursor") or None
    return page_result(
        messages, total_known=None, next_page_token=cursor, truncated=bool(cursor),
        limits_applied={"limit": limit}, untrusted_content=True,
    )


async def get_user(user_id: str, token: str) -> dict[str, Any]:
    """Read a Slack user profile without requesting the separate email scope."""
    if not user_id or len(user_id) > 256 or any(ord(ch) < 32 for ch in user_id):
        raise ValueError("A valid Slack user_id is required")
    async with pooled_request_client(SLACK_CLIENT, timeout=8.0) as client:
        response = await client.get(f"{_BASE}/users.info", headers=_headers(token), params={"user": user_id})
    user = _check_slack_body(response, "get_user").get("user") or {}
    profile = user.get("profile") or {}
    return {
        "id": str(user.get("id") or user_id),
        "name": str(user.get("name") or ""),
        "real_name": str(user.get("real_name") or profile.get("real_name") or ""),
        "display_name": str(profile.get("display_name") or ""),
        "title": str(profile.get("title") or ""),
        "is_bot": bool(user.get("is_bot")),
        "deleted": bool(user.get("deleted")),
        "untrusted_content": True,
    }


async def get_channel_info(channel_id: str, token: str) -> dict[str, Any]:
    """Read channel topic/purpose and provider-reported member count."""
    if not channel_id or len(channel_id) > 256 or any(ord(ch) < 32 for ch in channel_id):
        raise ValueError("A valid Slack channel_id is required")
    async with pooled_request_client(SLACK_CLIENT, timeout=8.0) as client:
        response = await client.get(
            f"{_BASE}/conversations.info", headers=_headers(token), params={"channel": channel_id},
        )
    channel = _check_slack_body(response, "get_channel_info").get("channel") or {}
    topic = channel.get("topic") or {}
    purpose = channel.get("purpose") or {}
    return {
        "id": str(channel.get("id") or channel_id),
        "name": str(channel.get("name") or ""),
        "is_private": bool(channel.get("is_private")),
        "is_archived": bool(channel.get("is_archived")),
        "member_count": channel.get("num_members"),
        "topic": str(topic.get("value") or ""),
        "purpose": str(purpose.get("value") or ""),
        "untrusted_content": True,
    }
