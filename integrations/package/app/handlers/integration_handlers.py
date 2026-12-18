"""
Integration API handlers — Jira, Teams, Slack, Gmail, Google Drive, Google Calendar.
All endpoints are called by the chat service tool layer.
Results are cached in Redis (TTL = INTEGRATIONS_CACHE_TTL seconds).
"""
from __future__ import annotations
import base64
import hashlib
import hmac
import logging
import os
import urllib.parse
import httpx
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import RedirectResponse
from jose import jwt as _jwt
from pydantic import BaseModel

from package.app.managers import (
    jira_client,
    teams_client,
    slack_client,
    gmail_client,
    google_drive_client,
    google_cal_client,
)
from package.app.managers.cache import cache_delete, cache_get, cache_set
from package.app.managers.gmail_client import GmailAuthError, GmailConfigError
from package.app.settings import settings
from package.app.models.provider_capabilities import CapabilityNotAvailable, page_result
from sharedlib.http_client import GMAIL_CLIENT, GOOGLE_CAL_CLIENT, GOOGLE_DRIVE_CLIENT, JIRA_CLIENT, SLACK_CLIENT, TEAMS_CLIENT, pooled_request_client

router = APIRouter()
logger = logging.getLogger(__name__)


async def _oauth_user_auth_state(user_id: str) -> dict | None:
    """Load authoritative authorization state for an OAuth start/callback identity."""
    try:
        from sqlalchemy import select
        from sharedlib.db.database import AsyncSessionLocal
        from sharedlib.db.models import User
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(User.role, User.is_active, User.auth_version, User.tenant_id)
                .where(User.user_id == user_id)
            )
            row = result.first()
        if row is None:
            return None
        return {
            "role": row.role.value if hasattr(row.role, "value") else str(row.role),
            "is_active": bool(row.is_active),
            "auth_version": int(row.auth_version or 0),
            "tenant_id": str(row.tenant_id or settings.DEFAULT_TENANT_ID),
        }
    except Exception as exc:
        logger.warning("OAuth user-state validation failed user=%s error_type=%s", user_id, type(exc).__name__)
        return None


async def _resolve_user_from_auth_param(token: str = "", code: str = "") -> str:
    """
    Resolve user_id from either:
    - ?code=<short_code>  (preferred — short-lived, never a JWT in the URL)
    - ?token=<jwt>        (legacy — still accepted for backward compat)
    Returns user_id string or empty string on failure.
    """
    # Short-code path (preferred): matches ShortCode(key="wl_oauth_code") key pattern
    if code:
        try:
            from package.app.managers.cache import get_redis
            import json as _json
            r = get_redis()
            # Reverse map: wl_oauth_code_code_<code> -> {user_id}
            reverse_raw = await r.getdel(f"wl_oauth_code_code_{code}")
            if not reverse_raw:
                return ""
            reverse = _json.loads(reverse_raw)
            user_id = str(reverse.get("user_id", ""))
            if not user_id:
                return ""
            # Consume the user-keyed payload too, retaining the authorization
            # version captured when the short code was issued.
            user_raw = await r.getdel(f"wl_oauth_code_{user_id}")
            if not user_raw:
                return ""
            issued = _json.loads(user_raw)
            if str(issued.get("code") or "") != str(code):
                return ""
            current = await _oauth_user_auth_state(user_id)
            if not current or not current["is_active"]:
                return ""
            try:
                issued_version = int(issued.get("auth_version", 0) or 0)
            except (TypeError, ValueError):
                return ""
            if issued_version != current["auth_version"]:
                return ""
            if str(issued.get("role", "MEMBER")) != current["role"]:
                return ""
            if str(issued.get("tenant_id") or settings.DEFAULT_TENANT_ID) != current["tenant_id"]:
                return ""
            return user_id
        except Exception:
            return ""
    # Legacy JWT path
    if token:
        try:
            payload = _jwt.decode(
                token,
                settings.JWT_SECRET_KEY,
                algorithms=[settings.JWT_ALGORITHM],
            )
            if payload.get("kind") != "access":
                return ""
            user_id = str(payload.get("sub") or "")
            if not user_id:
                return ""
            from sqlalchemy import select
            from sharedlib.db.database import AsyncSessionLocal
            from sharedlib.db.models import User
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(
                        User.role,
                        User.is_active,
                        User.auth_version,
                        User.tenant_id,
                    ).where(User.user_id == user_id)
                )
                row = result.first()
            if row is None or not row.is_active:
                return ""
            current_role = row.role.value if hasattr(row.role, "value") else str(row.role)
            current_tenant = str(row.tenant_id or settings.DEFAULT_TENANT_ID)
            if int(payload.get("auth_version", 0) or 0) != int(row.auth_version or 0):
                return ""
            if str(payload.get("role", "MEMBER")) != current_role:
                return ""
            if str(payload.get("tenant_id") or settings.DEFAULT_TENANT_ID) != current_tenant:
                return ""
            return user_id
        except Exception:
            return ""
    return ""


async def _user_store_token(
    user_id: str,
    provider: str,
    access_token: str | None,
    refresh_token: str | None = None,
    expires_at: str | None = None,
    scopes: str | None = None,
) -> bool:
    """Store OAuth token in user service via RabbitMQ. Returns True on success."""
    try:
        from sharedlib.communication.call_service import acall_service
        resp = await acall_service(
            request_data={
                "method": "oauth_token_upsert",
                "request": {
                    "user_id":       user_id,
                    "provider":      provider,
                    "access_token":  access_token,
                    "refresh_token": refresh_token,
                    "expires_at":    expires_at,
                    "scopes":        scopes,
                },
            },
            destination="wl_user_exchange",
            source="wl_integrations_exchange",
        )
        return resp.get("code") in (200, 201)
    except Exception as e:
        logger.error("_user_store_token failed user=%s provider=%s err=%s", user_id, provider, e)
        return False


async def _user_get_token(user_id: str, provider: str) -> dict:
    """Get OAuth token from user service via RabbitMQ."""
    try:
        from sharedlib.communication.call_service import acall_service
        resp = await acall_service(
            request_data={
                "method": "oauth_token_get_raw",
                "request": {"user_id": user_id, "provider": provider},
            },
            destination="wl_user_exchange",
            source="wl_integrations_exchange",
        )
        if resp.get("code") == 200:
            return resp.get("response", {})
    except Exception as e:
        logger.warning("_user_get_token failed user=%s provider=%s err=%s", user_id, provider, e)
    return {}


def _granted_scope_set(value: str | None) -> set[str]:
    """Normalize OAuth scope strings from Slack (comma) and Graph (space)."""
    import re
    return {part.strip().casefold() for part in re.split(r"[\s,]+", str(value or "")) if part.strip()}


async def _missing_stored_scopes(user_id: str, provider: str, required: set[str]) -> list[str]:
    """Check scopes actually granted to this connected user's stored token."""
    token_data = await _user_get_token(user_id, provider)
    granted = _granted_scope_set(token_data.get("scopes") or token_data.get("scope"))
    return sorted(scope for scope in required if scope.casefold() not in granted)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _gmail_err(e: Exception, label: str, user_id: str = ""):
    """Gmail error mapping — never echoes the request URL or provider body."""
    from package.app.managers.gmail_client import GmailAuthError, GmailConfigError
    if isinstance(e, GmailConfigError):
        if user_id:
            import asyncio as _aio
            try:
                from package.app.managers.connections import set_user_connection
                _aio.get_event_loop().create_task(
                    set_user_connection(user_id, "email", is_active=False, auth_failure_reason="configuration_error")
                )
            except Exception:
                pass
        raise HTTPException(status_code=503, detail="Gmail is unavailable due to a configuration issue; contact your administrator")
    if isinstance(e, GmailAuthError):
        if user_id:
            import asyncio as _aio
            try:
                from package.app.managers.connections import set_user_connection
                _aio.get_event_loop().create_task(
                    set_user_connection(user_id, "email", is_active=False, auth_failure_reason="grant_revoked")
                )
            except Exception:
                pass
        raise HTTPException(status_code=401, detail="Gmail authorization is invalid; reconnect Gmail")
    if isinstance(e, ValueError):
        raise HTTPException(status_code=400, detail=f"{label} error: {e}")
    if isinstance(e, httpx.HTTPStatusError) and e.response is not None:
        code = e.response.status_code
        logger.warning("%s error: provider status=%s", label, code)
        if code in (401,):
            raise HTTPException(status_code=401, detail="Gmail authorization is invalid; reconnect Gmail")
        if code == 403:
            try:
                body = e.response.json()
                err_obj = body.get("error", {})
                reason = " ".join([
                    str(err_obj.get("status", "") if isinstance(err_obj, dict) else err_obj or ""),
                    str(err_obj.get("message", "") if isinstance(err_obj, dict) else ""),
                    " ".join(str(d.get("reason", "")) for d in (err_obj.get("errors", []) if isinstance(err_obj, dict) else [])),
                ]).lower()
            except Exception:
                reason = ""
            if any(kw in reason for kw in ("ratelimit", "rate_limit", "quota", "resource_exhausted", "rateLimitExceeded".lower(), "userRateLimitExceeded".lower())):
                raise HTTPException(status_code=429, detail="Gmail rate limit reached; try again shortly")
            raise HTTPException(status_code=403, detail="Gmail permission is insufficient; reconnect Gmail")
        if code == 404:
            raise HTTPException(status_code=404, detail=f"{label} error: not found")
        if code == 429:
            raise HTTPException(status_code=429, detail="Gmail rate limit reached; try again shortly")
        raise HTTPException(status_code=502, detail=f"{label} error: provider returned HTTP {code}")
    logger.warning("%s error: %s", label, type(e).__name__)
    raise HTTPException(status_code=502, detail=f"{label} error: {type(e).__name__}")


def _err(e: Exception, label: str, user_id: str = ""):
    if label.startswith("Gmail"):
        _gmail_err(e, label, user_id=user_id)
    logger.warning("%s error: %s", label, e)
    raise HTTPException(status_code=502, detail=f"{label} error: {e}")


def _permission_capability_result(exc: Exception, capability: str) -> dict | None:
    """Turn only explicit provider auth/permission denials into typed capabilities.

    A 403 that is actually a quota/rate-limit error is NOT a missing capability;
    it is a transient throttle and must not be reported as disconnected.
    """
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response is None:
        return None
    code = exc.response.status_code
    if code == 401:
        return CapabilityNotAvailable(
            capability,
            "Provider returned HTTP 401; the integration may be disconnected or the OAuth token has been revoked.",
        ).as_result()
    if code == 403:
        try:
            body = exc.response.json()
            err_obj = body.get("error", {})
            reason = " ".join([
                str(err_obj.get("status", "") if isinstance(err_obj, dict) else err_obj or ""),
                str(err_obj.get("message", "") if isinstance(err_obj, dict) else ""),
                " ".join(str(d.get("reason", "")) for d in (err_obj.get("errors", []) if isinstance(err_obj, dict) else [])),
            ]).lower()
        except Exception:
            reason = ""
        if any(kw in reason for kw in ("ratelimit", "rate_limit", "quota", "resource_exhausted", "ratelimitexceeded", "userratelimitexceeded")):
            return None  # transient throttle — not a capability absence
        return CapabilityNotAvailable(
            capability,
            "Provider returned HTTP 403; the integration may be missing the required OAuth/API permission.",
        ).as_result()
    return None


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/ping")
async def ping():
    return {"pong": True}


@router.get("/status")
async def integration_status(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
    x_tenant_id: str = Header(default="", alias="X-Tenant-Id"),
):
    """
    Return which plugins are connected for this user.
    For authenticated users (X-User-Id + X-Internal-Secret present), returns
    only what is explicitly connected in the DB — no env-var leakage.
    For anonymous/internal callers, falls back to env-var booleans.
    """
    if not x_user_id or not _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        # Anonymous / internal caller — env-var baseline only
        return {
            "jira":         bool(settings.JIRA_BASE_URL and settings.JIRA_API_TOKEN),
            "teams":        bool(settings.TEAMS_CLIENT_ID and settings.TEAMS_CLIENT_SECRET),
            "slack":        bool(settings.SLACK_BOT_TOKEN),
            "email":        bool(settings.GMAIL_REFRESH_TOKEN),
            "google_cal":   bool(settings.GOOGLE_CAL_CLIENT_ID and settings.GOOGLE_CAL_CLIENT_SECRET),
            "google_drive": bool(settings.GOOGLE_DRIVE_CLIENT_ID and settings.GOOGLE_DRIVE_CLIENT_SECRET),
        }

    # Authenticated user — return only explicit DB rows, all others are false
    all_plugins = ["jira", "teams", "slack", "email", "google_cal", "google_drive"]
    try:
        from package.app.managers.connections import get_user_connections, get_user_connection_statuses
        user_connections = await get_user_connections(x_user_id, tenant_id=x_tenant_id or None)
        user_statuses = await get_user_connection_statuses(x_user_id, tenant_id=x_tenant_id or None)
        result = {p: bool(user_connections.get(p, False)) for p in all_plugins}
        result["status"] = {p: user_statuses.get(p, "not_connected") for p in all_plugins}
        return result
    except Exception as e:
        logger.warning("status: DB lookup failed user=%s err=%s", x_user_id, e)
        return {p: False for p in all_plugins}


# ── Plugin Connections (per-user) ────────────────────────────────────────────

class ConnectionRequest(BaseModel):
    is_active: bool = True


@router.put("/connections/{plugin_name}")
async def set_connection(
    plugin_name: str,
    req: ConnectionRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
    x_tenant_id: str = Header(default="", alias="X-Tenant-Id"),
):
    """Mark a plugin as connected or disconnected for a specific user."""
    if not x_user_id or not _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(401, "Unauthorized")
    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(x_user_id, plugin_name, req.is_active, tenant_id=x_tenant_id or None)
        return {"plugin": plugin_name, "is_active": req.is_active, "user_id": x_user_id}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("set_connection error: %s", e)
        raise HTTPException(500, "Failed to update connection")



# Atlassian OAuth 2.0 (3LO). offline_access is required to receive a refresh token;
# write:jira-work is needed for create_issue.
# read:board-scope:jira-software is required for the Agile API (/rest/agile/1.0/board, /sprint).
_JIRA_AUTH_URL  = "https://auth.atlassian.com/authorize"
_JIRA_TOKEN_URL = "https://auth.atlassian.com/oauth/token"
_JIRA_SCOPES    = " ".join([
    "read:jira-work",
    "write:jira-work",
    "read:jira-user",
    "read:board-scope:jira-software",
    "read:sprint:jira-software",
    "write:sprint:jira-software",
    "read:project:jira",
    "read:issue-details:jira",
    "read:jql:jira",
    "offline_access",
])


async def _ensure_valid_jira_token(user_id: str, token_data: dict) -> dict:
    """Return current Jira OAuth token data, refreshing and persisting when expired."""
    from datetime import datetime, timedelta, timezone

    data = dict(token_data or {})
    access_token = str(data.get("access_token") or "")
    refresh_token = str(data.get("refresh_token") or "")
    expires_at_value = data.get("expires_at")
    expired = not bool(access_token)
    if expires_at_value:
        try:
            expires_at = datetime.fromisoformat(str(expires_at_value))
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            expired = expired or datetime.now(timezone.utc) >= expires_at
        except (TypeError, ValueError):
            expired = True

    if not expired:
        return data
    if not refresh_token:
        try:
            from package.app.managers.connections import set_user_connection
            await set_user_connection(
                user_id, "jira", is_active=False,
                auth_failure_reason="no_refresh_token",
            )
        except Exception:
            pass
        raise HTTPException(status_code=409, detail="Jira authorization expired; reconnect Jira")

    from package.app.managers.connections import read_connection_generation
    observed_generation = await read_connection_generation(user_id, "jira")

    _JIRA_CONFIG_CODES = {"invalid_client", "unauthorized_client", "invalid_request"}

    try:
        async with pooled_request_client(JIRA_CLIENT, timeout=10.0) as client:
            response = await client.post(
                _JIRA_TOKEN_URL,
                headers={"Content-Type": "application/json"},
                json={
                    "grant_type": "refresh_token",
                    "client_id": settings.JIRA_CLIENT_ID,
                    "client_secret": settings.JIRA_CLIENT_SECRET,
                    "refresh_token": refresh_token,
                },
            )
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError):
        logger.warning("Jira token refresh network error user=%s", user_id)
        try:
            from package.app.managers.connections import set_user_connection
            await set_user_connection(
                user_id, "jira", is_active=True,
                auth_failure_reason="network_error",
                observed_generation=observed_generation,
            )
        except Exception:
            pass
        raise HTTPException(status_code=503, detail="Jira is temporarily unavailable; try again shortly")

    if response.status_code == 429:
        logger.warning("Jira token refresh rate limited user=%s", user_id)
        try:
            from package.app.managers.connections import set_user_connection
            await set_user_connection(
                user_id, "jira", is_active=True,
                auth_failure_reason="provider_5xx",
                observed_generation=observed_generation,
            )
        except Exception:
            pass
        raise HTTPException(status_code=503, detail="Jira is temporarily unavailable; try again shortly")

    if response.status_code >= 500:
        logger.warning("Jira token refresh provider 5xx user=%s status=%s", user_id, response.status_code)
        try:
            from package.app.managers.connections import set_user_connection
            await set_user_connection(
                user_id, "jira", is_active=True,
                auth_failure_reason="provider_5xx",
                observed_generation=observed_generation,
            )
        except Exception:
            pass
        raise HTTPException(status_code=503, detail="Jira is temporarily unavailable; try again shortly")

    if response.status_code != 200:
        try:
            err_code = response.json().get("error", "")
        except Exception:
            err_code = ""
        if err_code in _JIRA_CONFIG_CODES:
            logger.warning("Jira token refresh config error user=%s code=%s", user_id, err_code)
            try:
                from package.app.managers.connections import set_user_connection
                await set_user_connection(
                    user_id, "jira", is_active=False,
                    auth_failure_reason="configuration_error",
                    observed_generation=observed_generation,
                )
            except Exception:
                pass
            raise HTTPException(status_code=503, detail="Jira is unavailable due to a configuration issue; contact your administrator")
        logger.warning("Jira token refresh failed user=%s provider_status=%s code=%s", user_id, response.status_code, err_code)
        try:
            from package.app.managers.connections import set_user_connection
            await set_user_connection(
                user_id, "jira", is_active=False,
                auth_failure_reason="grant_revoked",
                observed_generation=observed_generation,
            )
        except Exception:
            pass
        raise HTTPException(status_code=409, detail="Jira authorization expired; reconnect Jira")

    try:
        refreshed = response.json()
        new_access = str(refreshed.get("access_token") or "")
        new_refresh = str(refreshed.get("refresh_token") or refresh_token)
        expires_in = max(1, int(refreshed.get("expires_in", 3600)))
    except (TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Jira returned an invalid token refresh response")
    if not new_access:
        raise HTTPException(status_code=502, detail="Jira returned an invalid token refresh response")

    new_expires_at = (datetime.now(timezone.utc) + timedelta(seconds=expires_in)).isoformat()
    scopes = str(data.get("scopes") or "")
    if not await _user_store_token(user_id, "jira", new_access, new_refresh, new_expires_at, scopes):
        raise HTTPException(status_code=503, detail="Could not persist refreshed Jira authorization")

    data.update({
        "access_token": new_access,
        "refresh_token": new_refresh,
        "expires_at": new_expires_at,
        "scopes": scopes,
    })
    return data


@router.get("/jira/auth")
async def jira_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    """
    Start the Jira OAuth 2.0 (3LO) flow.
    Accepts ?code=<short_code> (preferred) or ?token=<jwt> (legacy).
    """
    if not settings.JIRA_CLIENT_ID:
        raise HTTPException(400, "JIRA_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, "", user_id)

    params = {
        "audience":      "api.atlassian.com",
        "client_id":     settings.JIRA_CLIENT_ID,
        "redirect_uri":  settings.JIRA_REDIRECT_URI,
        "response_type": "code",
        "scope":         _JIRA_SCOPES,
        "state":         state,
        "prompt":        "consent",
    }
    return RedirectResponse(f"{_JIRA_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/jira/callback")
async def jira_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    """
    Exchange auth code for Jira access + refresh tokens.
    Fetches the Atlassian cloud_id via accessible-resources.
    Stores access_token + cloud_id server-side. Redirects to frontend.
    """
    frontend = settings.FRONTEND_URL

    if error:
        logger.warning("Jira OAuth error: %s", error)
        return RedirectResponse(f"{frontend}?plugin_error=jira&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        logger.warning("Jira callback: unknown or expired state=%s", state)
        return RedirectResponse(f"{frontend}?plugin_error=jira&reason=invalid_state")

    _, user_id = pkce

    # Step 1: Exchange code for tokens
    async with pooled_request_client(JIRA_CLIENT, timeout=15.0) as c:
        r = await c.post(
            _JIRA_TOKEN_URL,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json={
                "grant_type":    "authorization_code",
                "client_id":     settings.JIRA_CLIENT_ID,
                "client_secret": settings.JIRA_CLIENT_SECRET,
                "code":          code,
                "redirect_uri":  settings.JIRA_REDIRECT_URI,
            },
        )
        if r.status_code != 200:
            logger.error("Jira token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=jira&reason=token_exchange_failed")
        tokens = r.json()

    access_token  = tokens.get("access_token", "")
    refresh_token = tokens.get("refresh_token", "")
    expires_in    = int(tokens.get("expires_in", 0))
    scope         = tokens.get("scope", "")

    if not access_token:
        logger.error("Jira callback: no access_token returned for user %s", user_id)
        return RedirectResponse(f"{frontend}?plugin_error=jira&reason=no_access_token")

    # Step 2: Discover every accessible site. Never silently select the first
    # site when the OAuth account has more than one Atlassian workspace.
    try:
        resources = await jira_client.get_accessible_resources(access_token)
        resources = [
            item for item in (resources or [])
            if isinstance(item, dict) and item.get("id") and item.get("url")
        ]
        if not resources:
            logger.warning("Jira OAuth: no accessible resources for user %s", user_id)
            return RedirectResponse(f"{frontend}?plugin_error=jira&reason=no_accessible_resources")
    except Exception as e:
        logger.error("Jira accessible-resources failed user=%s err=%s", user_id, e)
        return RedirectResponse(f"{frontend}?plugin_error=jira&reason=cloud_id_failed")

    from datetime import datetime, timedelta, timezone
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    ).isoformat() if expires_in else None

    # A single accessible site is unambiguous and preserves the existing flow.
    # Multiple sites are saved as an authenticated-but-unselected connection;
    # the user must choose before any Jira tool can execute.
    selected_cloud_id = str(resources[0].get("id") or "") if len(resources) == 1 else ""
    stored_scopes = f"{scope}|cloud_id:{selected_cloud_id}" if selected_cloud_id else scope
    if not await _user_store_token(
        user_id, "jira", access_token, refresh_token or None, expires_at, stored_scopes
    ):
        return RedirectResponse(f"{frontend}?plugin_error=jira&reason=storage_failed")

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "jira", is_active=bool(selected_cloud_id))
    except Exception as e:
        logger.warning("Jira OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)

    if not selected_cloud_id:
        logger.info("Jira OAuth discovered %d sites; workspace selection required user=%s", len(resources), user_id)
        return RedirectResponse(f"{frontend}?plugin_workspace_required=jira")

    logger.info("Jira OAuth complete user=%s cloud=%s scope=%s", user_id, selected_cloud_id, scope)
    return RedirectResponse(f"{frontend}?plugin_connected=jira")


class JiraWorkspaceSelectionRequest(BaseModel):
    cloud_id: str


@router.get("/jira/workspaces")
async def jira_list_workspaces(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """List Atlassian sites available to the authenticated user before selection."""
    if not x_user_id or not _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(status_code=401, detail="Unauthorized")

    token_data = await _user_get_token(x_user_id, "jira")
    if not token_data:
        raise HTTPException(status_code=404, detail="Jira connection not found")
    token_data = await _ensure_valid_jira_token(x_user_id, token_data)
    access_token = str(token_data.get("access_token") or "")
    try:
        resources = await jira_client.get_accessible_resources(access_token)
    except Exception as exc:
        logger.warning("Jira workspace discovery failed user=%s error_type=%s", x_user_id, type(exc).__name__)
        raise HTTPException(status_code=409, detail="Jira authorization expired; reconnect Jira")

    scopes = str(token_data.get("scopes") or "")
    selected = next((part.split(":", 1)[1] for part in scopes.split("|") if part.startswith("cloud_id:")), "")
    workspaces = [
        {"cloud_id": str(item.get("id") or ""), "name": str(item.get("name") or ""), "url": str(item.get("url") or "")}
        for item in (resources or [])
        if isinstance(item, dict) and item.get("id") and item.get("url")
    ]
    return {"workspaces": workspaces, "selected_cloud_id": selected or None}


@router.put("/jira/workspace")
async def jira_select_workspace(
    req: JiraWorkspaceSelectionRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Persist a selected site only after verifying it against Atlassian resources."""
    if not x_user_id or not _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(status_code=401, detail="Unauthorized")
    cloud_id = str(req.cloud_id or "").strip()
    if not cloud_id or len(cloud_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid Jira workspace")

    token_data = await _user_get_token(x_user_id, "jira")
    if not token_data:
        raise HTTPException(status_code=404, detail="Jira connection not found")
    token_data = await _ensure_valid_jira_token(x_user_id, token_data)
    access_token = str(token_data.get("access_token") or "")
    try:
        resources = await jira_client.get_accessible_resources(access_token)
    except Exception as exc:
        logger.warning("Jira workspace validation failed user=%s error_type=%s", x_user_id, type(exc).__name__)
        raise HTTPException(status_code=409, detail="Jira authorization expired; reconnect Jira")

    selected = next((
        item for item in (resources or [])
        if isinstance(item, dict) and str(item.get("id") or "") == cloud_id
    ), None)
    if not selected:
        raise HTTPException(status_code=403, detail="The selected Jira workspace is not accessible to this account")

    scope_parts = [part for part in str(token_data.get("scopes") or "").split("|") if not part.startswith("cloud_id:")]
    stored_scopes = "|".join(scope_parts + [f"cloud_id:{cloud_id}"])
    if not await _user_store_token(
        x_user_id,
        "jira",
        access_token,
        token_data.get("refresh_token"),
        token_data.get("expires_at"),
        stored_scopes,
    ):
        raise HTTPException(status_code=503, detail="Could not save Jira workspace selection")

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(x_user_id, "jira", is_active=True)
    except Exception as exc:
        logger.exception("Jira workspace connection activation failed user=%s", x_user_id)
        raise HTTPException(status_code=503, detail="Could not activate Jira connection")

    return {
        "connected": True,
        "selected_cloud_id": cloud_id,
        "workspace_name": str(selected.get("name") or ""),
        "workspace_url": str(selected.get("url") or ""),
    }


# ── Jira token resolver ───────────────────────────────────────────────────────

def _secret_ok(provided: str, expected: str) -> bool:
    """Constant-time secret check that cannot raise on non-ASCII header values."""
    if not expected:
        return False
    return hmac.compare_digest(str(provided or "").encode("utf-8"), str(expected).encode("utf-8"))


async def _cache_get_authorized(key: str, user_id: str, internal_secret: str):
    """Cache reads happen only for authorized callers.

    Without this a request with a wrong/missing internal secret still received any
    user's cached provider data, because the cache lookup ran before authorization.
    """
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        return None
    return await cache_get(key)


async def _resolve_jira_token(user_id: str, internal_secret: str) -> tuple[str, str]:
    """
    Returns (access_token, cloud_id) for OAuth mode.
    Auto-refreshes the Atlassian access token if expired.
    Only works for users who have explicitly connected Jira.
    cloud_id is encoded in scopes as "<scopes>|cloud_id:<id>"
    """
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        return "", ""
    
    # Check if user has explicitly connected Jira
    try:
        from package.app.managers.connections import get_user_connections
        user_connections = await get_user_connections(user_id)
        if not user_connections.get("jira", False):
            logger.debug("Jira not connected for user=%s, skipping token resolution", user_id)
            return "", ""
    except Exception as e:
        logger.warning("Failed to check Jira connection status user=%s err=%s", user_id, e)
        return "", ""
    
    try:
        data = await _user_get_token(user_id, "jira")
        if not data:
            logger.warning("Jira connected but no tokens found for user=%s", user_id)
            return "", ""
        data = await _ensure_valid_jira_token(user_id, data)
        scopes = str(data.get("scopes") or "")
        cloud_id = next((part.split(":", 1)[1] for part in scopes.split("|") if part.startswith("cloud_id:")), "")
        if not cloud_id:
            logger.warning("Jira connected but no cloud_id in scopes for user=%s", user_id)
            return "", ""
        return str(data.get("access_token") or ""), cloud_id

    except Exception as e:
        logger.warning("_resolve_jira_token failed user=%s err=%s", user_id, e)
    return "", ""


# ── Jira ──────────────────────────────────────────────────────────────────────

def _jira_err(e: Exception, label: str):
    """Map Jira errors to HTTP exceptions."""
    if isinstance(e, ValueError) and "not configured" in str(e).lower():
        raise HTTPException(400, str(e))
    if isinstance(e, ValueError):
        raise HTTPException(400, f"{label}: {e}")
    if isinstance(e, httpx.HTTPStatusError) and e.response is not None:
        code = e.response.status_code
        try:
            body = e.response.json()
            provider_detail = str(body.get("errorMessages", [""]) or [""])[0:200]
        except Exception:
            provider_detail = ""
        logger.warning("%s error: provider status=%s detail=%s", label, code, provider_detail)
        if code == 400:
            raise HTTPException(400, f"{label}: invalid request — {provider_detail}" if provider_detail else f"{label}: invalid request")
        if code == 401:
            raise HTTPException(401, "Jira authorization is invalid; reconnect Jira")
        if code == 403:
            raise HTTPException(403, "Jira permission is insufficient; reconnect Jira")
        if code == 404:
            raise HTTPException(404, f"{label}: not found")
        if code == 429:
            raise HTTPException(429, "Jira rate limit reached; try again shortly")
        raise HTTPException(502, f"{label}: provider returned HTTP {code}")
    logger.warning("%s error: %s", label, type(e).__name__)
    raise HTTPException(502, f"{label}: {type(e).__name__}")


async def _require_jira_read_token(user_id: str, internal_secret: str) -> tuple[str, str]:
    """Resolve a per-user Jira token while distinguishing disconnected from expired auth."""
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(401, "Jira request is unauthorized")
    try:
        from package.app.managers.connections import get_user_connections
        connections = await get_user_connections(user_id)
    except Exception as exc:
        logger.warning("Jira connection lookup failed: %s", type(exc).__name__)
        raise HTTPException(502, "Jira connection service is temporarily unavailable") from exc
    if not connections.get("jira", False):
        raise HTTPException(401, "Jira is not connected; connect Jira from the Plugins page")
    token, cloud_id = await _resolve_jira_token(user_id, internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira authorization has expired or is unavailable; reconnect Jira")
    return token, cloud_id


def _jira_read_err(exc: Exception, label: str) -> None:
    """Map provider failures for new Jira READ endpoints without exposing provider text."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        status = exc.response.status_code
        messages = {
            400: f"{label}: invalid request; check the issue key and pagination arguments",
            401: "Jira authorization is invalid or expired; reconnect Jira",
            403: f"{label}: your Jira account lacks the required read permission",
            404: f"{label}: requested resource was not found",
            429: "Jira rate limit reached; retry shortly",
        }
        if status in messages:
            raise HTTPException(status, messages[status]) from exc
        raise HTTPException(502, "Jira provider is temporarily unavailable") from exc
    logger.warning("%s failed: %s", label, type(exc).__name__)
    raise HTTPException(502, "Jira provider is temporarily unavailable") from exc


@router.get("/jira/projects")
async def jira_projects(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    key = f"jira:projects:{x_user_id or 'env'}:{cloud_id}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await jira_client.list_projects(token=token, cloud_id=cloud_id)
    except Exception as e:
        _err(e, "Jira projects")
    await cache_set(key, data, ttl=120)
    return data


class JiraCreateIssueRequest(BaseModel):
    project: str
    summary: str
    description: str = ""
    issue_type: str = "Task"


@router.post("/jira/issue")
async def jira_create_issue(
    req: JiraCreateIssueRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    try:
        return await jira_client.create_issue(
            req.project, req.summary, req.description, req.issue_type,
            token=token, cloud_id=cloud_id,
        )
    except Exception as e:
        _err(e, "Jira create issue")


class JiraUpdateIssueRequest(BaseModel):
    summary: str | None = None
    description: str | None = None
    labels: list[str] | None = None
    priority: str | None = None
    assignee_account_id: str | None = None


class JiraTransitionRequest(BaseModel):
    transition: str
    comment: str = ""


class JiraCommentRequest(BaseModel):
    body: str


async def _jira_write_context(x_user_id: str, x_internal_secret: str) -> tuple[str, str]:
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    return token, cloud_id


async def _jira_forget_issue(x_user_id: str, issue_key: str, cloud_id: str = "") -> None:
    await cache_delete(f"jira:issue:{x_user_id or 'env'}:{cloud_id}:{issue_key}")


@router.put("/jira/issue/{issue_key}")
async def jira_update_issue(
    issue_key: str,
    req: JiraUpdateIssueRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        result = await jira_client.update_issue(
            issue_key, req.summary, req.description, req.labels, req.priority, req.assignee_account_id,
            token=token, cloud_id=cloud_id,
        )
    except Exception as e:
        _jira_err(e, "Jira update issue")
    await _jira_forget_issue(x_user_id, issue_key, cloud_id)
    return result


@router.get("/jira/issue/{issue_key}/transitions")
async def jira_issue_transitions(
    issue_key: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        return {"items": await jira_client.list_transitions(issue_key, token=token, cloud_id=cloud_id)}
    except Exception as e:
        _jira_err(e, "Jira transitions")


@router.post("/jira/issue/{issue_key}/transition")
async def jira_transition_issue(
    issue_key: str,
    req: JiraTransitionRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        result = await jira_client.transition_issue(
            issue_key, req.transition, req.comment, token=token, cloud_id=cloud_id,
        )
    except LookupError as exc:
        raise HTTPException(409, f"That transition is not available. Available: {exc}") from exc
    except Exception as e:
        _jira_err(e, "Jira transition issue")
    await _jira_forget_issue(x_user_id, issue_key, cloud_id)
    return result


@router.post("/jira/issue/{issue_key}/comment")
async def jira_add_comment(
    issue_key: str,
    req: JiraCommentRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        result = await jira_client.add_comment(issue_key, req.body, token=token, cloud_id=cloud_id)
    except Exception as e:
        _jira_err(e, "Jira add comment")
    await _jira_forget_issue(x_user_id, issue_key, cloud_id)
    return result


@router.post("/jira/issue/{issue_key}/sprint")
async def jira_move_issue(
    issue_key: str,
    req: dict,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        result = await jira_client.move_issue(issue_key, str(req.get("sprint") or ""), token=token, cloud_id=cloud_id, user_id=x_user_id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:
        _jira_err(e, "Jira move issue")
    await _jira_forget_issue(x_user_id, issue_key, cloud_id)
    return result


@router.post("/jira/sprints")
async def jira_save_sprint(
    req: dict,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        return await jira_client.save_sprint(req, token=token, cloud_id=cloud_id, user_id=x_user_id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    except Exception as e:
        _jira_err(e, "Jira save sprint")


@router.delete("/jira/issue/{issue_key}")
async def jira_delete_issue(
    issue_key: str,
    delete_subtasks: bool = Query(default=False),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _jira_write_context(x_user_id, x_internal_secret)
    try:
        result = await jira_client.delete_issue(issue_key, delete_subtasks, token=token, cloud_id=cloud_id)
    except Exception as e:
        _jira_err(e, "Jira delete issue")
    await _jira_forget_issue(x_user_id, issue_key, cloud_id)
    return result


@router.get("/jira/issues")
async def jira_issues(
    project: str = Query(default=""),
    status: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    project = project or settings.JIRA_DEFAULT_PROJECT
    if not project:
        raise HTTPException(400, "project parameter required")
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    key = f"jira:issues:{x_user_id or 'env'}:{cloud_id}:{project}:{status}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await jira_client.list_issues(project, status, token=token, cloud_id=cloud_id)
    except Exception as e:
        _err(e, "Jira issues")
    await cache_set(key, data)
    return data


@router.get("/jira/projects/page")
async def jira_projects_page(
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Additive paginated projects endpoint; legacy /jira/projects remains a list."""
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    try:
        return await jira_client.list_projects_page(token=token, cloud_id=cloud_id, limit=limit, page_token=page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "jira.list_projects")
        if unavailable:
            return unavailable
        _jira_err(exc, "Jira projects page")
    except Exception as exc:
        _jira_err(exc, "Jira projects page")


@router.get("/jira/user/resolve")
async def jira_resolve_user(
    name: str = Query(..., min_length=1, max_length=254),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Resolve a display name to a Jira accountId (or currentUser() for 'me')."""
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    try:
        return await jira_client.resolve_assignee(name, token=token, cloud_id=cloud_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _jira_err(exc, "Jira resolve user")


@router.get("/jira/issues/page")
async def jira_issues_page(
    project: str = Query(default=""),
    status: str = Query(default=""),
    assignee: str = Query(default=""),
    text: str = Query(default=""),
    updated_after: str = Query(default=""),
    updated_before: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=100),
    page_token: str = Query(default=""),
    issue_type: str = Query(default=""),
    unassigned: bool = Query(default=False),
    status_category: str = Query(default=""),
    count_only: bool = Query(default=False),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Validated JQL search with explicit pagination metadata."""
    project = project or settings.JIRA_DEFAULT_PROJECT
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    try:
        return await jira_client.list_issues_page(
            project=project, status=status, assignee=assignee, text=text,
            updated_after=updated_after, updated_before=updated_before,
            limit=limit, page_token=page_token, token=token, cloud_id=cloud_id,
            issue_type=issue_type, unassigned=unassigned, status_category=status_category,
            count_only=count_only, user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "jira.search_issues")
        if unavailable:
            return unavailable
        _jira_err(exc, "Jira issues page")
    except Exception as exc:
        _jira_err(exc, "Jira issues page")


@router.get("/jira/sprints/page")
async def jira_sprints_page(
    state: str = Query(default="active"),
    project: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=100),
    start_at: int = Query(default=0, ge=0),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    try:
        return await jira_client.list_sprints_page(
            state=state, project=project, limit=limit, start_at=start_at, page_token=page_token,
            token=token, cloud_id=cloud_id, user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "jira.list_sprints")
        if unavailable:
            return unavailable
        _jira_err(exc, "Jira sprints page")
    except Exception as exc:
        _jira_err(exc, "Jira sprints page")


@router.get("/jira/issue/{issue_key}")
async def jira_issue(
    issue_key: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _resolve_jira_token(x_user_id, x_internal_secret)
    if not token or not cloud_id:
        raise HTTPException(401, "Jira is not connected or the session has expired; reconnect Jira from the Plugins page.")
    key = f"jira:issue:{x_user_id or 'env'}:{cloud_id}:{issue_key}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await jira_client.get_issue(issue_key, token=token, cloud_id=cloud_id, user_id=x_user_id)
    except Exception as e:
        _jira_err(e, "Jira issue")
    await cache_set(key, data, ttl=30)
    return data


@router.get("/jira/sprints/{sprint_id}/issues/page")
async def jira_sprint_issues_page(
    sprint_id: str,
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _require_jira_read_token(x_user_id, x_internal_secret)
    try:
        sprint_id = await jira_client.resolve_sprint(sprint_id, token, cloud_id, x_user_id)
        return await jira_client.list_sprint_issues_page(
            sprint_id, limit=limit, page_token=page_token, token=token, cloud_id=cloud_id, user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _jira_read_err(exc, "Jira sprint issues")
    except Exception as exc:
        _jira_read_err(exc, "Jira sprint issues")


@router.get("/jira/issue/{issue_key}/changelog/page")
async def jira_issue_changelog_page(
    issue_key: str,
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _require_jira_read_token(x_user_id, x_internal_secret)
    try:
        return await jira_client.get_issue_changelog_page(
            issue_key, limit=limit, page_token=page_token, token=token, cloud_id=cloud_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _jira_read_err(exc, "Jira issue changelog")
    except Exception as exc:
        _jira_read_err(exc, "Jira issue changelog")


@router.get("/jira/issue/{issue_key}/links/page")
async def jira_issue_links_page(
    issue_key: str,
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _require_jira_read_token(x_user_id, x_internal_secret)
    try:
        return await jira_client.get_issue_links_page(
            issue_key, limit=limit, page_token=page_token, token=token, cloud_id=cloud_id, user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _jira_read_err(exc, "Jira issue links")
    except Exception as exc:
        _jira_read_err(exc, "Jira issue links")


@router.get("/jira/epics/{epic_key}/children/page")
async def jira_epic_children_page(
    epic_key: str,
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _require_jira_read_token(x_user_id, x_internal_secret)
    try:
        return await jira_client.list_epic_children_page(
            epic_key, limit=limit, page_token=page_token, token=token, cloud_id=cloud_id, user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _jira_read_err(exc, "Jira epic children")
    except Exception as exc:
        _jira_read_err(exc, "Jira epic children")


@router.get("/jira/boards/page")
async def jira_boards_page(
    project: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=100),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token, cloud_id = await _require_jira_read_token(x_user_id, x_internal_secret)
    try:
        return await jira_client.list_boards_page(
            project=project, limit=limit, page_token=page_token, token=token, cloud_id=cloud_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _jira_read_err(exc, "Jira boards")
    except Exception as exc:
        _jira_read_err(exc, "Jira boards")


# ── Slack OAuth (OAuth 2.0) ──────────────────────────────────────────────────

_SLACK_AUTH_URL  = "https://slack.com/oauth/v2/authorize"
_SLACK_TOKEN_URL = "https://slack.com/api/oauth.v2.access"
_SLACK_SCOPES    = "channels:read,channels:history,chat:write,groups:read,groups:history,channels:join,users:read"
_SLACK_USER_SCOPES = "search:read"


@router.get("/slack/auth")
async def slack_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    """
    Start the Slack OAuth 2.0 flow.
    Accepts ?code=<short_code> (preferred) or ?token=<jwt> (legacy).
    """
    if not settings.SLACK_CLIENT_ID:
        raise HTTPException(400, "SLACK_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, "", user_id)

    params = {
        "client_id":    settings.SLACK_CLIENT_ID,
        "redirect_uri": settings.SLACK_REDIRECT_URI,
        "scope":        _SLACK_SCOPES,
        "user_scope":   _SLACK_USER_SCOPES,
        "state":        state,
    }
    return RedirectResponse(f"{_SLACK_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/slack/callback")
async def slack_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    """
    Exchange auth code for a Slack bot token, store it server-side,
    redirect to frontend. Token is NEVER placed in the redirect URL.
    """
    frontend = settings.FRONTEND_URL

    if error:
        logger.warning("Slack OAuth error: %s", error)
        return RedirectResponse(f"{frontend}?plugin_error=slack&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        logger.warning("Slack callback: unknown or expired state=%s", state)
        return RedirectResponse(f"{frontend}?plugin_error=slack&reason=invalid_state")

    _, user_id = pkce

    async with pooled_request_client(SLACK_CLIENT, timeout=15.0) as c:
        r = await c.post(
            _SLACK_TOKEN_URL,
            data={
                "client_id":     settings.SLACK_CLIENT_ID,
                "client_secret": settings.SLACK_CLIENT_SECRET,
                "code":          code,
                "redirect_uri":  settings.SLACK_REDIRECT_URI,
            },
        )
        if r.status_code != 200:
            logger.error("Slack token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=slack&reason=token_exchange_failed")
        tokens = r.json()

    if not tokens.get("ok"):
        err = tokens.get("error", "unknown")
        logger.error("Slack token exchange error for user %s: %s", user_id, err)
        return RedirectResponse(f"{frontend}?plugin_error=slack&reason={urllib.parse.quote(err)}")

    # Slack v2 returns the bot token under authed_user or access_token
    access_token = tokens.get("access_token") or (tokens.get("authed_user") or {}).get("access_token", "")
    scope        = tokens.get("scope", "")
    user_access_token = (tokens.get("authed_user") or {}).get("access_token", "")
    user_scope = (tokens.get("authed_user") or {}).get("scope", "")

    if not access_token:
        logger.error("Slack callback: no access_token returned for user %s", user_id)
        return RedirectResponse(f"{frontend}?plugin_error=slack&reason=no_access_token")

    if not await _user_store_token(user_id, "slack", access_token, None, None, scope):
        return RedirectResponse(f"{frontend}?plugin_error=slack&reason=storage_failed")
    # Slack search.messages requires a user token with search:read; keep it separate
    # so the bot token remains available for channel history and sending messages.
    if user_access_token and user_scope:
        await _user_store_token(user_id, "slack_search", user_access_token, None, None, user_scope)

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "slack", is_active=True)
    except Exception as e:
        logger.warning("Slack OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)

    logger.info("Slack OAuth complete for user %s scope=%s", user_id, scope)
    return RedirectResponse(f"{frontend}?plugin_connected=slack")


# ── Slack ─────────────────────────────────────────────────────────────────────

class SlackMessageRequest(BaseModel):
    channel: str
    text: str


def _slack_read_err(e: Exception, label: str, user_id: str = ""):
    from package.app.managers.slack_client import (
        SlackAuthError, SlackNotInChannelError, SlackRateLimitedError,
        SlackChannelNotFoundError, SlackUserNotFoundError,
    )
    if isinstance(e, SlackAuthError):
        _slack_mark_revoked(str(e), user_id)
        raise HTTPException(401, "Slack authorization expired; reconnect Slack") from e
    if isinstance(e, SlackNotInChannelError):
        ch = e.channel or "the requested channel"
        raise HTTPException(403, f"The Slack bot or account is not a member of {ch}; invite it to the channel and retry") from e
    if isinstance(e, SlackRateLimitedError):
        raise HTTPException(429, "Slack rate limit reached; retry shortly") from e
    if isinstance(e, (SlackChannelNotFoundError, SlackUserNotFoundError)):
        raise HTTPException(404, "Slack channel, thread, or user was not found") from e
    logger.warning("%s failed error_type=%s", label, type(e).__name__)
    raise HTTPException(502, "Slack is temporarily unavailable") from e

def _slack_mark_revoked(error_code: str, user_id: str) -> None:
    """Persist grant_revoked for Slack when the error code confirms revocation.

    not_authed is excluded: it indicates a missing token in the request (a code
    bug), not a revoked user grant. Marking the connection inactive on not_authed
    would incorrectly disconnect a valid connection.
    """
    if not user_id or error_code == "not_authed":
        return
    import asyncio as _aio
    try:
        from package.app.managers.connections import set_user_connection
        _aio.get_event_loop().create_task(
            set_user_connection(user_id, "slack", is_active=False, auth_failure_reason="grant_revoked")
        )
    except Exception:
        pass

def _slack_err(e: Exception, label: str, user_id: str = ""):
    """Map typed Slack errors to HTTP exceptions."""
    from package.app.managers.slack_client import (
        SlackAuthError, SlackNotInChannelError, SlackRateLimitedError, SlackChannelNotFoundError,
    )
    if isinstance(e, SlackAuthError):
        _slack_mark_revoked(str(e), user_id)
        raise HTTPException(401, "Slack authorization is invalid; reconnect Slack from the Plugins page")
    if isinstance(e, SlackNotInChannelError):
        ch = e.channel or "the channel"
        raise HTTPException(403, f"The bot is not in {ch}; invite it first")
    if isinstance(e, SlackRateLimitedError):
        raise HTTPException(429, f"Slack is rate limiting; try again in {e.retry_after} seconds")
    if isinstance(e, SlackChannelNotFoundError):
        raise HTTPException(404, f"Slack channel not found: {e.channel}")
    _err(e, label)


@router.post("/slack/message")
async def slack_send(
    req: SlackMessageRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(400, "Slack not configured")
    try:
        return await slack_client.send_message(req.channel, req.text, token=token, user_id=x_user_id)
    except Exception as e:
        _slack_err(e, "Slack send")


class SlackMessageUpdateRequest(BaseModel):
    channel: str
    ts: str
    text: str


@router.patch("/slack/message")
async def slack_update_message(
    req: SlackMessageUpdateRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(400, "Slack not configured")
    try:
        return await slack_client.update_message(req.channel, req.ts, req.text, token=token, user_id=x_user_id)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as e:
        _slack_err(e, "Slack update message", x_user_id)


@router.delete("/slack/message")
async def slack_delete_message(
    channel: str = Query(...),
    ts: str = Query(...),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(400, "Slack not configured")
    try:
        return await slack_client.delete_message(channel, ts, token=token, user_id=x_user_id)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as e:
        _slack_err(e, "Slack delete message", x_user_id)


@router.get("/slack/channels")
async def slack_channels(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    key = f"slack:channels:{x_user_id or 'env'}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await slack_client.list_channels(token=token)
    except Exception as e:
        _err(e, "Slack channels")
    await cache_set(key, data, ttl=120)
    return data


@router.get("/slack/history")
async def slack_history(
    channel: str = Query(...),
    limit: int = Query(default=10),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    try:
        return await slack_client.get_channel_history(channel, limit, token=token, user_id=x_user_id)
    except Exception as e:
        _slack_err(e, "Slack history")


@router.get("/slack/channels/page")
async def slack_channels_page(
    limit: int = Query(default=20, ge=1, le=200),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    try:
        return await slack_client.list_channels_page(token=token, limit=limit, page_token=page_token)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _slack_err(exc, "Slack channel page")


@router.get("/slack/history/page")
async def slack_history_page(
    channel: str = Query(...),
    limit: int = Query(default=20, ge=1, le=200),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    try:
        result = await slack_client.get_channel_history_page(channel, limit, token, page_token, user_id=x_user_id)
        # Enrich messages with resolved display names and formatted timestamps.
        items = result.get("items") or []
        import asyncio as _asyncio
        async def _enrich(msg: dict) -> dict:
            uid = msg.get("user", "")
            name = await slack_client.resolve_user_name(uid, token, x_user_id) if uid else ""
            return {**msg, "display_name": name, "ts_fmt": slack_client._fmt_ts(msg.get("ts", ""))}
        enriched = await _asyncio.gather(*(_enrich(m) for m in items))
        result = {**result, "items": list(enriched)}
        return result
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _slack_err(exc, "Slack history page")


@router.get("/slack/search/page")
async def slack_search_page(
    query: str = Query(..., min_length=1, max_length=500),
    limit: int = Query(default=20, ge=1, le=100),
    page_token: str = Query(default=""), count_only: bool = Query(default=False),
    max_channels: int = Query(default=settings.SLACK_SEARCH_MAX_CHANNELS, ge=1, le=20),
    per_channel_limit: int = Query(default=settings.SLACK_SEARCH_MESSAGES_PER_CHANNEL, ge=1, le=100),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    # Token resolution order for search:
    # 1. Per-user slack_search token (user-scoped, required for search:read).
    # 2. Per-user bot-scoped slack token via _resolve_token (connection-checked).
    # Both paths require a valid X-Internal-Secret and a connected Slack account.
    # An absent/invalid secret, missing user ID, or unconnected user all yield
    # an empty token and a 401 before the Slack API is called.
    token = ""
    if x_user_id and _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        try:
            search_token_data = await _user_get_token(x_user_id, "slack_search")
            token = search_token_data.get("access_token") or ""
        except Exception as exc:
            logger.info("Slack user search token unavailable; falling back to bot-token search: %s", type(exc).__name__)
    if not token:
        token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    try:
        result = await slack_client.search_messages_page(
            query, token=token, limit=limit, page_token=page_token,
            max_channels=max_channels, per_channel_limit=per_channel_limit, user_id=x_user_id,
            count_only=count_only,
        )
        # Enrich search results with resolved display names and formatted timestamps.
        items = result.get("items") or []
        import asyncio as _asyncio
        bot_token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
        async def _enrich_search(msg: dict) -> dict:
            uid = msg.get("user", "")
            name = await slack_client.resolve_user_name(uid, bot_token, x_user_id) if uid else ""
            return {**msg, "display_name": name, "ts_fmt": slack_client._fmt_ts(msg.get("ts", ""))}
        enriched = await _asyncio.gather(*(_enrich_search(m) for m in items))
        return {**result, "items": list(enriched)}
    except CapabilityNotAvailable as exc:
        result = exc.as_result()
        result.update({
            "limits_applied": {
                "max_channels": max_channels,
                "messages_per_channel": per_channel_limit,
            },
            "completeness_note": (
                "Slack search was unavailable; no result set was produced. These are the configured "
                "bounds for the bounded recent-history fallback, not a completed scan."
            ),
        })
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _slack_err(exc, "Slack search")


@router.get("/slack/thread-replies/page")
async def slack_thread_replies_page(
    channel_id: str = Query(..., min_length=1, max_length=256),
    thread_ts: str = Query(..., min_length=1, max_length=64),
    limit: int = Query(default=15, ge=1, le=15),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    missing = await _missing_stored_scopes(
        x_user_id, "slack", {"channels:history", "groups:history", "users:read"},
    )
    if missing:
        return CapabilityNotAvailable(
            "slack.get_thread_replies", "Missing required Slack OAuth scope(s): " + ", ".join(missing) + ". Reconnect Slack to grant them.",
        ).as_result()
    try:
        result = await slack_client.get_thread_replies_page(channel_id, thread_ts, token, limit, page_token)
        import asyncio as _asyncio
        async def _enrich(message: dict) -> dict:
            uid = message.get("user", "")
            display = await slack_client.resolve_user_name(uid, token, x_user_id) if uid else ""
            return {**message, "display_name": display, "ts_fmt": slack_client._fmt_ts(message.get("ts", ""))}
        result["items"] = list(await _asyncio.gather(*(_enrich(item) for item in result.get("items", []))))
        return result
    except CapabilityNotAvailable as exc:
        reason = str(getattr(exc, "reason", "") or "")
        if "not_allowed_token_type" in reason or "missing_scope" in reason:
            return CapabilityNotAvailable(
                "slack.get_thread_replies",
                "Slack thread replies for public/private channels require a Slack user token with channels:history (public) or groups:history (private). The current connection supplied a bot token or did not grant the required user-token scope; this capability is unavailable with the stored token.",
            ).as_result()
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401:
            raise HTTPException(401, "Slack authorization expired; reconnect Slack") from exc
        if code == 400:
            raise HTTPException(400, "Slack rejected the thread read request; verify the channel and thread identifiers.") from exc
        if code == 403:
            return CapabilityNotAvailable("slack.get_thread_replies", "Slack denied thread access; verify channel membership and the applicable channels:history or groups:history user-token scope.").as_result()
        if code == 404:
            raise HTTPException(404, "Slack channel or thread was not found") from exc
        if code == 429:
            raise HTTPException(429, "Slack rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Slack is temporarily unavailable") from exc
    except Exception as exc:
        _slack_read_err(exc, "Slack thread replies")


@router.get("/slack/user")
async def slack_get_user(
    user_id: str = Query(..., min_length=1, max_length=256),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    missing = await _missing_stored_scopes(x_user_id, "slack", {"users:read"})
    if missing:
        return CapabilityNotAvailable("slack.get_user", "Missing required Slack OAuth scope(s): " + ", ".join(missing) + ". Reconnect Slack to grant them.").as_result()
    try:
        return await slack_client.get_user(user_id, token)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401: raise HTTPException(401, "Slack authorization expired; reconnect Slack") from exc
        if code == 400: raise HTTPException(400, "Slack rejected the user lookup request; verify the user ID.") from exc
        if code == 403: return CapabilityNotAvailable("slack.get_user", "Slack denied user lookup; verify users:read.").as_result()
        if code == 404: raise HTTPException(404, "Slack user was not found") from exc
        if code == 429: raise HTTPException(429, "Slack rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Slack is temporarily unavailable") from exc
    except Exception as exc:
        _slack_read_err(exc, "Slack user lookup")


@router.get("/slack/channel-info")
async def slack_get_channel_info(
    channel_id: str = Query(..., min_length=1, max_length=256),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_token("slack", x_user_id, x_internal_secret, settings.SLACK_BOT_TOKEN)
    if not token:
        raise HTTPException(401, "Slack is not connected; connect Slack from the Plugins page")
    missing = await _missing_stored_scopes(x_user_id, "slack", {"channels:read", "groups:read"})
    if missing:
        return CapabilityNotAvailable("slack.get_channel_info", "Missing required Slack OAuth scope(s): " + ", ".join(missing) + ". Reconnect Slack to grant them.").as_result()
    try:
        return await slack_client.get_channel_info(channel_id, token)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401: raise HTTPException(401, "Slack authorization expired; reconnect Slack") from exc
        if code == 400: raise HTTPException(400, "Slack rejected the channel lookup request; verify the channel ID.") from exc
        if code == 403: return CapabilityNotAvailable("slack.get_channel_info", "Slack denied channel information; verify channels:read/groups:read.").as_result()
        if code == 404: raise HTTPException(404, "Slack channel was not found") from exc
        if code == 429: raise HTTPException(429, "Slack rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Slack is temporarily unavailable") from exc
    except Exception as exc:
        _slack_read_err(exc, "Slack channel information")


# ── Microsoft Teams OAuth (OAuth 2.0 with Microsoft Graph) ────────────────────

_TEAMS_AUTH_URL  = "https://login.microsoftonline.com/common/oauth2/v2.0/authorize"
_TEAMS_TOKEN_URL = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
_TEAMS_SCOPES    = "Team.ReadBasic.All Channel.ReadBasic.All ChannelMessage.Read.All ChannelMessage.Send ChannelMessage.ReadWrite TeamMember.Read.All User.ReadBasic.All Chat.ReadWrite offline_access"


@router.get("/teams/auth")
async def teams_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    """
    Start the Microsoft Teams OAuth 2.0 flow.
    Accepts ?code=<short_code> (preferred) or ?token=<jwt> (legacy).
    """
    if not settings.TEAMS_CLIENT_ID:
        raise HTTPException(400, "TEAMS_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, "", user_id)

    params = {
        "client_id":     settings.TEAMS_CLIENT_ID,
        "redirect_uri":  settings.TEAMS_REDIRECT_URI,
        "response_type": "code",
        "scope":         _TEAMS_SCOPES,
        "state":         state,
    }
    return RedirectResponse(f"{_TEAMS_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/teams/callback")
async def teams_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    """
    Exchange auth code for a Microsoft access token, store it server-side,
    redirect to frontend. Token is NEVER placed in the redirect URL.
    """
    frontend = settings.FRONTEND_URL

    if error:
        logger.warning("Teams OAuth error: %s", error)
        return RedirectResponse(f"{frontend}?plugin_error=teams&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        logger.warning("Teams callback: unknown or expired state=%s", state)
        return RedirectResponse(f"{frontend}?plugin_error=teams&reason=invalid_state")

    _, user_id = pkce

    async with pooled_request_client(TEAMS_CLIENT, timeout=15.0) as c:
        r = await c.post(
            _TEAMS_TOKEN_URL,
            data={
                "client_id":     settings.TEAMS_CLIENT_ID,
                "client_secret": settings.TEAMS_CLIENT_SECRET,
                "code":          code,
                "grant_type":    "authorization_code",
                "redirect_uri":  settings.TEAMS_REDIRECT_URI,
            },
        )
        if r.status_code != 200:
            logger.error("Teams token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=teams&reason=token_exchange_failed")
        tokens = r.json()

    access_token = tokens.get("access_token", "")
    refresh_token = tokens.get("refresh_token", "")
    expires_in    = int(tokens.get("expires_in", 0))
    scope         = tokens.get("scope", "")

    if not access_token:
        logger.error("Teams callback: no access_token returned for user %s", user_id)
        return RedirectResponse(f"{frontend}?plugin_error=teams&reason=no_access_token")

    from datetime import datetime, timedelta, timezone
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    ).isoformat() if expires_in else None
    if not await _user_store_token(user_id, "teams", access_token, refresh_token or None, expires_at, scope):
        return RedirectResponse(f"{frontend}?plugin_error=teams&reason=storage_failed")

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "teams", is_active=True)
    except Exception as e:
        logger.warning("Teams OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)

    logger.info("Teams OAuth complete for user %s scope=%s", user_id, scope)
    return RedirectResponse(f"{frontend}?plugin_connected=teams")


async def _resolve_teams_token(user_id: str, internal_secret: str) -> str:
    """Return a valid Teams access token, refreshing if needed."""
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(401, "Teams not connected")
    try:
        from package.app.managers.connections import get_user_connections
        user_connections = await get_user_connections(user_id)
    except Exception as e:
        logger.warning("_resolve_teams_token: connection check failed user=%s err=%s", user_id, e)
        raise HTTPException(401, "Teams not connected")
    if not user_connections.get("teams", False):
        raise HTTPException(401, "Teams not connected")
    try:
        data = await _user_get_token(user_id, "teams") or {}
    except Exception as e:
        logger.warning("_resolve_teams_token: token fetch failed user=%s err=%s", user_id, e)
        raise HTTPException(401, "Teams not connected")
    if not data.get("refresh_token"):
        raise HTTPException(401, "Teams not connected")
    return await _refresh_oauth_token(
        user_id=user_id,
        provider="teams",
        provider_label="Microsoft Teams",
        token_url=_TEAMS_TOKEN_URL,
        http_client_key=TEAMS_CLIENT,
        client_id=settings.TEAMS_CLIENT_ID,
        client_secret=settings.TEAMS_CLIENT_SECRET,
        scopes=data.get("scopes", ""),
        refresh_token=data["refresh_token"],
        access_token=data.get("access_token", ""),
        expires_at_str=data.get("expires_at"),
    )


# ── Teams ──────────────────────────────────────────────────────────────────────

class TeamsMessageRequest(BaseModel):
    team_id: str
    channel_id: str
    content: str


@router.post("/teams/message")
async def teams_send(
    req: TeamsMessageRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.send_message(req.team_id, req.channel_id, req.content, access_token=access_token)
    except Exception as e:
        _err(e, "Teams send")


class TeamsMessageUpdateRequest(BaseModel):
    team_id: str
    channel_id: str
    message_id: str
    content: str
    reply_id: str = ""


def _teams_write_err(e: Exception, label: str, capability: str):
    """Map Graph write failures; 403 means the signed-in user cannot change that message."""
    if isinstance(e, httpx.HTTPStatusError) and e.response is not None and e.response.status_code in (401, 403):
        if e.response.status_code == 401:
            raise HTTPException(401, "Teams authorization is invalid; reconnect Teams from the Plugins page") from e
        return CapabilityNotAvailable(
            capability,
            "Teams refused this change: you can only edit or delete your own messages, and the connection needs the ChannelMessage.ReadWrite permission (reconnect Teams).",
        ).as_result()
    if isinstance(e, httpx.HTTPStatusError) and e.response is not None and e.response.status_code == 404:
        raise HTTPException(404, f"{label}: message not found") from e
    _err(e, label)


@router.patch("/teams/message")
async def teams_update_message(
    req: TeamsMessageUpdateRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.update_channel_message(
            req.team_id, req.channel_id, req.message_id, req.content, access_token, reply_id=req.reply_id,
        )
    except Exception as e:
        return _teams_write_err(e, "Teams update message", "teams.update_message")


@router.delete("/teams/message")
async def teams_delete_message(
    team_id: str = Query(...),
    channel_id: str = Query(...),
    message_id: str = Query(...),
    reply_id: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.delete_channel_message(team_id, channel_id, message_id, access_token, reply_id=reply_id)
    except Exception as e:
        return _teams_write_err(e, "Teams delete message", "teams.delete_message")


@router.get("/teams/teams")
async def teams_list_teams(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    key = f"teams:teams:{x_user_id}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await teams_client.list_teams(access_token=access_token)
    except Exception as e:
        _err(e, "Teams list teams")
    await cache_set(key, data, ttl=120)
    return data


@router.get("/teams/channels")
async def teams_list_channels(
    team_id: str = Query(...),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    key = f"teams:channels:{x_user_id}:{team_id}"
    if cached := await _cache_get_authorized(key, x_user_id, x_internal_secret):
        return cached
    try:
        data = await teams_client.list_channels(team_id, access_token=access_token)
    except Exception as e:
        _err(e, "Teams list channels")
    await cache_set(key, data, ttl=120)
    return data


@router.get("/teams/messages")
async def teams_channel_messages(
    team_id: str = Query(...),
    channel_id: str = Query(...),
    top: int = Query(default=50),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.get_channel_messages(team_id, channel_id, access_token=access_token, top=top)
    except Exception as e:
        _err(e, "Teams messages")


@router.get("/teams/messages/replies/page")
async def teams_message_replies_page(
    team_id: str = Query(..., min_length=1, max_length=256),
    channel_id: str = Query(..., min_length=1, max_length=256),
    message_id: str = Query(..., min_length=1, max_length=256),
    limit: int = Query(default=50, ge=1, le=50),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    missing = await _missing_stored_scopes(x_user_id, "teams", {"ChannelMessage.Read.All"})
    if missing:
        return CapabilityNotAvailable("teams.get_message_replies", "Missing required Microsoft Graph scope(s): " + ", ".join(missing) + ". Reconnect Teams to grant them.").as_result()
    try:
        return await teams_client.get_message_replies_page(team_id, channel_id, message_id, token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401: raise HTTPException(401, "Teams authorization expired; reconnect Teams") from exc
        if code == 400: raise HTTPException(400, "Microsoft Graph rejected the message-replies request; verify the supplied IDs.") from exc
        unavailable = _permission_capability_result(exc, "teams.get_message_replies")
        if unavailable: return unavailable
        if code == 404: raise HTTPException(404, "Teams channel message was not found") from exc
        if code == 429: raise HTTPException(429, "Microsoft Graph rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc
    except Exception as exc:
        logger.warning("Teams message replies failed error_type=%s", type(exc).__name__)
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc


@router.get("/teams/chats/page")
async def teams_list_chats_page(
    limit: int = Query(default=20, ge=1, le=50),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    missing = await _missing_stored_scopes(x_user_id, "teams", {"Chat.ReadWrite"})
    if missing:
        return CapabilityNotAvailable("teams.list_chats", "Missing required Microsoft Graph scope(s): " + ", ".join(missing) + ". Reconnect Teams to grant them.").as_result()
    try:
        return await teams_client.list_chats_page(token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401: raise HTTPException(401, "Teams authorization expired; reconnect Teams") from exc
        if code == 400: raise HTTPException(400, "Microsoft Graph rejected the chat-list request.") from exc
        unavailable = _permission_capability_result(exc, "teams.list_chats")
        if unavailable: return unavailable
        if code == 404: raise HTTPException(404, "The signed-in user's Teams chats were not found.") from exc
        if code == 429: raise HTTPException(429, "Microsoft Graph rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc
    except Exception as exc:
        logger.warning("Teams chat listing failed error_type=%s", type(exc).__name__)
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc


@router.get("/teams/chats/messages/page")
async def teams_chat_messages_page(
    chat_id: str = Query(..., min_length=1, max_length=512),
    limit: int = Query(default=50, ge=1, le=50),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    missing = await _missing_stored_scopes(x_user_id, "teams", {"Chat.ReadWrite"})
    if missing:
        return CapabilityNotAvailable("teams.get_chat_messages", "Missing required Microsoft Graph scope(s): " + ", ".join(missing) + ". Reconnect Teams to grant them.").as_result()
    try:
        return await teams_client.get_chat_messages_page(chat_id, token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 401: raise HTTPException(401, "Teams authorization expired; reconnect Teams") from exc
        if code == 400: raise HTTPException(400, "Microsoft Graph rejected the chat-messages request; verify the chat ID.") from exc
        unavailable = _permission_capability_result(exc, "teams.get_chat_messages")
        if unavailable: return unavailable
        if code == 404: raise HTTPException(404, "Teams chat was not found") from exc
        if code == 429: raise HTTPException(429, "Microsoft Graph rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc
    except Exception as exc:
        logger.warning("Teams chat messages failed error_type=%s", type(exc).__name__)
        raise HTTPException(502, "Microsoft Teams is temporarily unavailable") from exc


@router.get("/teams/token")
async def teams_token(
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Internal: a valid (refreshed if needed) Teams access token for this user."""
    if not x_user_id or not _secret_ok(x_internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(401, "Unauthorized")
    return {"access_token": await _resolve_teams_token(x_user_id, x_internal_secret)}


@router.get("/teams/me")
async def teams_me(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.get_user_info(access_token=access_token)
    except Exception as e:
        _err(e, "Teams me")


@router.get("/teams/members")
async def teams_members(
    team_id: str = Query(...),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.list_team_members(team_id, access_token=access_token)
    except Exception as e:
        _err(e, "Teams members")


@router.get("/teams/search")
async def teams_search(
    team_id: str = Query(...),
    q: str = Query(...),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.search_messages(team_id, q, access_token=access_token)
    except Exception as e:
        _err(e, "Teams search")


@router.get("/teams/teams/page")
async def teams_list_teams_page(
    limit: int = Query(default=20, ge=1, le=100), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.list_teams_page(token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "teams.list_teams")
        if unavailable:
            return unavailable
        _err(exc, "Teams teams page")
    except Exception as exc:
        _err(exc, "Teams teams page")


@router.get("/teams/channels/page")
async def teams_list_channels_page(
    team_id: str = Query(...), limit: int = Query(default=20, ge=1, le=100), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.list_channels_page(team_id, token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "teams.list_channels")
        if unavailable:
            return unavailable
        _err(exc, "Teams channels page")
    except Exception as exc:
        _err(exc, "Teams channels page")


@router.get("/teams/messages/page")
async def teams_channel_messages_page(
    team_id: str = Query(...), channel_id: str = Query(...),
    limit: int = Query(default=50, ge=1, le=50), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.get_channel_messages_page(team_id, channel_id, token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 403:
            raise HTTPException(403, (
                "Microsoft Graph denied access to channel messages. "
                "An admin must grant the ChannelMessage.Read.All application permission "
                "(or the delegated ChannelMessage.Read.All scope) in Azure AD."
            )) from exc
        unavailable = _permission_capability_result(exc, "teams.get_messages")
        if unavailable:
            return unavailable
        _err(exc, "Teams messages page")
    except Exception as exc:
        _err(exc, "Teams messages page")


@router.get("/teams/resolve")
async def teams_resolve_names(
    team_name: str = Query(..., min_length=1, max_length=256),
    channel_name: str = Query(..., min_length=1, max_length=256),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Resolve team and channel names to IDs."""
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.resolve_team_and_channel(team_name, channel_name, token)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 0
        if code == 403:
            raise HTTPException(403, (
                "Microsoft Graph denied access. "
                "An admin must grant the ChannelMessage.Read.All permission in Azure AD."
            )) from exc
        _err(exc, "Teams resolve names")
    except Exception as exc:
        _err(exc, "Teams resolve names")


@router.get("/teams/members/page")
async def teams_members_page(
    team_id: str = Query(...), limit: int = Query(default=20, ge=1, le=100), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.list_team_members_page(team_id, token, limit, page_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "teams.list_members")
        if unavailable:
            return unavailable
        _err(exc, "Teams members page")
    except Exception as exc:
        _err(exc, "Teams members page")


@router.get("/teams/user")
async def teams_user(
    user_id: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.get_user_info(token, user_id=user_id)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _err(exc, "Teams user info")


@router.get("/teams/search/page")
async def teams_search_page(
    q: str = Query(..., min_length=1, max_length=500), team_id: str = Query(default=""),
    after: str = Query(default=""), before: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=100), page_token: str = Query(default=""),
    count_only: bool = Query(default=False),
    max_teams: int = Query(default=settings.TEAMS_SEARCH_MAX_TEAMS, ge=1, le=20),
    max_channels_per_team: int = Query(default=settings.TEAMS_SEARCH_MAX_CHANNELS_PER_TEAM, ge=1, le=50),
    messages_per_channel: int = Query(default=settings.TEAMS_SEARCH_MESSAGES_PER_CHANNEL, ge=1, le=100),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token = await _resolve_teams_token(x_user_id, x_internal_secret)
    try:
        return await teams_client.search_messages_page(
            q, token, team_id=team_id, after=after, before=before, limit=limit, page_token=page_token,
            max_teams=max_teams, max_channels_per_team=max_channels_per_team,
            messages_per_channel=messages_per_channel,
            count_only=count_only,
        )
    except CapabilityNotAvailable as exc:
        result = exc.as_result()
        result.update({
            "limits_applied": {
                "max_teams": 1 if team_id else max_teams,
                "max_channels_per_team": max_channels_per_team,
                "messages_per_channel": messages_per_channel,
            },
            "completeness_note": (
                "Teams search was unavailable; no result set was produced. These are the configured "
                "scan bounds, not a completed scan."
            ),
        })
        return result
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        _err(exc, "Teams search")


# ── Gmail OAuth (PKCE + offline access) ──────────────────────────────────────

import os as _os

_GOOGLE_AUTH_URL  = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_PKCE_TTL_SECONDS = 600  # 10 minutes

_GMAIL_SCOPES = " ".join([
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
    # Permanent message deletion (messages.delete) is not covered by gmail.modify.
    "https://mail.google.com/",
])


def _pkce_pair() -> tuple[str, str]:
    """Return (code_verifier, code_challenge) using S256."""
    verifier  = base64.urlsafe_b64encode(_os.urandom(32)).rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode()).digest()
    ).rstrip(b"=").decode()
    return verifier, challenge


async def _pkce_store_set(state: str, verifier: str, user_id: str) -> None:
    """Store PKCE state bound to the current user authorization version."""
    import json as _json
    from package.app.managers.cache import get_redis

    auth_state = await _oauth_user_auth_state(user_id)
    if not auth_state or not auth_state["is_active"]:
        raise HTTPException(status_code=401, detail="User session is no longer active")
    await get_redis().setex(
        f"pkce:{state}",
        _PKCE_TTL_SECONDS,
        _json.dumps({
            "verifier": verifier,
            "user_id": user_id,
            "auth_version": auth_state["auth_version"],
            "role": auth_state["role"],
            "tenant_id": auth_state["tenant_id"],
        }),
    )


async def _pkce_store_pop(state: str) -> tuple[str, str] | None:
    """Consume PKCE state only when the user is still active and authorized."""
    import json as _json
    from package.app.managers.cache import get_redis
    key = f"pkce:{state}"
    # GETDEL is atomic: two concurrent callbacks with the same state cannot both win.
    raw = await get_redis().getdel(key)
    if not raw:
        return None
    try:
        data = _json.loads(raw)
        user_id = str(data.get("user_id") or "")
        if not user_id:
            return None
        current = await _oauth_user_auth_state(user_id)
        if not current or not current["is_active"]:
            return None
        if int(data.get("auth_version", 0) or 0) != current["auth_version"]:
            return None
        if str(data.get("role", "MEMBER")) != current["role"]:
            return None
        if str(data.get("tenant_id") or settings.DEFAULT_TENANT_ID) != current["tenant_id"]:
            return None
        return str(data.get("verifier") or ""), user_id
    except (TypeError, ValueError, KeyError):
        return None


async def _store_token_server_side(
    user_id: str,
    access_token: str,
    refresh_token: str,
    expires_in: int,
    scopes: str,
) -> None:
    from datetime import datetime, timedelta, timezone
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    ).isoformat() if expires_in else None
    ok = await _user_store_token(user_id, "gmail", access_token, refresh_token, expires_at, scopes)
    if not ok:
        logger.error("Failed to store Gmail token for user %s", user_id)
        raise RuntimeError("Token storage failed")


@router.get("/gmail/auth")
async def gmail_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    """
    Start the Gmail OAuth PKCE flow.
    Accepts ?code=<short_code> (preferred) or ?token=<jwt> (legacy).
    """
    if not settings.GMAIL_CLIENT_ID:
        raise HTTPException(400, "GMAIL_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    verifier, challenge = _pkce_pair()
    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, verifier, user_id)

    params = {
        "client_id":             settings.GMAIL_CLIENT_ID,
        "redirect_uri":          settings.GMAIL_REDIRECT_URI,
        "response_type":         "code",
        "scope":                 _GMAIL_SCOPES,
        "access_type":           "offline",
        "prompt":                "consent",
        "state":                 state,
        "code_challenge":        challenge,
        "code_challenge_method": "S256",
    }
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/gmail/callback")
async def gmail_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    """
    Exchange auth code for tokens, store them server-side, redirect to frontend.
    The refresh_token is NEVER sent to the frontend or placed in the URL.
    """
    frontend = settings.FRONTEND_URL

    if error:
        logger.warning("Gmail OAuth error from Google: %s", error)
        return RedirectResponse(f"{frontend}?plugin_error=gmail&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        logger.warning("Gmail callback: unknown or expired state=%s", state)
        return RedirectResponse(f"{frontend}?plugin_error=gmail&reason=invalid_state")

    verifier, user_id = pkce

    # Exchange code for tokens
    async with pooled_request_client(GMAIL_CLIENT, timeout=15.0) as c:
        exchange_payload: dict = {
            "code":          code,
            "client_id":     settings.GMAIL_CLIENT_ID,
            "redirect_uri":  settings.GMAIL_REDIRECT_URI,
            "grant_type":    "authorization_code",
            "code_verifier": verifier,
        }
        if settings.GMAIL_CLIENT_SECRET:
            exchange_payload["client_secret"] = settings.GMAIL_CLIENT_SECRET

        r = await c.post(_GOOGLE_TOKEN_URL, data=exchange_payload)
        if r.status_code != 200:
            logger.error("Gmail token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=gmail&reason=token_exchange_failed")
        tokens = r.json()

    access_token  = tokens.get("access_token", "")
    refresh_token = tokens.get("refresh_token", "")
    expires_in    = int(tokens.get("expires_in", 0))
    scopes        = tokens.get("scope", "")

    if not refresh_token:
        logger.error("Gmail callback: no refresh_token returned for user %s", user_id)
        return RedirectResponse(f"{frontend}?plugin_error=gmail&reason=no_refresh_token")

    # Store tokens server-side — never in the URL
    try:
        await _store_token_server_side(user_id, access_token, refresh_token, expires_in, scopes)
    except Exception:
        return RedirectResponse(f"{frontend}?plugin_error=gmail&reason=storage_failed")

    logger.info("Gmail OAuth complete for user %s", user_id)
    # Write plugin_connections row so per-user /status reflects this
    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "email", is_active=True)
    except Exception as e:
        logger.warning("Gmail OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)
        return RedirectResponse(f"{frontend}?plugin_error=gmail&reason=connection_registration_failed")
    # Only tell the frontend which plugin connected — no token data in URL
    return RedirectResponse(f"{frontend}?plugin_connected=gmail")


# ── Gmail ─────────────────────────────────────────────────────────────────────

class GmailSendRequest(BaseModel):
    to: str
    subject: str
    body: str


async def _resolve_token(provider: str, user_id: str, internal_secret: str, env_fallback: str) -> str:
    """Resolve a per-user provider token.

    Returns the user's stored access token when:
      - x_user_id is present, AND
      - x_internal_secret matches INTERNAL_SECRET, AND
      - the user has explicitly connected the provider.

    Returns "" in every other case — including missing user_id, missing secret,
    invalid secret, or a user who has not connected the provider.

    The env_fallback parameter is intentionally never returned: there is no
    authorized anonymous or service-account path through this function.
    All callers are the chat service, which always supplies both headers.
    """
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        # Missing user identity or failed secret check — reject unconditionally.
        # Do NOT fall back to a shared env token; that would grant the caller
        # access to workspace-wide data without any per-user authorization.
        logger.debug("_resolve_token: rejected provider=%s user_id_present=%s secret_ok=%s",
                     provider, bool(user_id), False)
        return ""
    try:
        from package.app.managers.connections import get_user_connections
        user_connections = await get_user_connections(user_id)
    except Exception as e:
        logger.warning("Failed to check %s connection status user=%s err=%s", provider, user_id, e)
        return ""
    if not user_connections.get(provider, False):
        logger.debug("%s not connected for user=%s", provider, user_id)
        return ""
    try:
        data = await _user_get_token(user_id, provider)
        token = data.get("access_token", "")
        if token:
            return token
    except Exception as e:
        logger.warning("_resolve_token failed provider=%s user=%s err=%s", provider, user_id, e)
    return ""


async def _resolve_gmail_token(user_id: str, internal_secret: str) -> dict:
    if user_id and _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        # Check if user has explicitly connected Gmail
        try:
            from package.app.managers.connections import get_user_connections
            user_connections = await get_user_connections(user_id)
            if not user_connections.get("email", False):
                logger.debug("Gmail not connected for user=%s", user_id)
                return {
                    "refresh_token": None,
                    "access_token":  None,
                    "expires_at":    None,
                }
        except Exception as e:
            logger.warning("Failed to check Gmail connection status user=%s err=%s", user_id, e)
            return {
                "refresh_token": None,
                "access_token":  None,
                "expires_at":    None,
            }
        
        try:
            data = await _user_get_token(user_id, "gmail")
            refresh_token = data.get("refresh_token", "")
            if refresh_token:
                expires_at = None
                if data.get("expires_at"):
                    try:
                        from datetime import datetime
                        expires_at = datetime.fromisoformat(data["expires_at"])
                    except ValueError:
                        pass
                return {
                    "refresh_token": refresh_token,
                    "access_token":  data.get("access_token"),
                    "expires_at":    expires_at,
                }
        except Exception as e:
            logger.warning("Per-user Gmail token lookup failed user=%s: %s", user_id, e)
    return {
        "refresh_token": None,
        "access_token":  None,
        "expires_at":    None,
    }


@router.get("/gmail/message/{message_id}/attachments")
async def gmail_list_attachments(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.list_attachments(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail list attachments")


@router.get("/gmail/message/{message_id}/attachment/{attachment_id}")
async def gmail_download_attachment(
    message_id: str,
    attachment_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.download_attachment(
            message_id, attachment_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail download attachment")


class GmailReplyRequest(BaseModel):
    message_id: str
    body: str


@router.get("/gmail/message/{message_id}/attachment/{attachment_id}/text")
async def gmail_read_attachment_text(
    message_id: str,
    attachment_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Read document text from an attachment without returning its encoded bytes."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.read_attachment_text(
            message_id, attachment_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        _gmail_err(exc, "Gmail read attachment text")
    except Exception as exc:
        _gmail_err(exc, "Gmail read attachment text")


@router.post("/gmail/reply")
async def gmail_reply(
    req: GmailReplyRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.reply_email(
            req.message_id, req.body,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail reply")


class GmailForwardRequest(BaseModel):
    message_id: str
    to: str
    body: str = ""


@router.post("/gmail/forward")
async def gmail_forward(
    req: GmailForwardRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.forward_email(
            req.message_id, req.to, req.body,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail forward")


class GmailModifyLabelsRequest(BaseModel):
    message_id: str
    add_labels: list[str] = []
    remove_labels: list[str] = []


@router.post("/gmail/labels/modify")
async def gmail_modify_labels(
    req: GmailModifyLabelsRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.modify_labels(
            req.message_id, req.add_labels, req.remove_labels,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail modify labels")


@router.post("/gmail/message/{message_id}/read")
async def gmail_mark_read(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.mark_read(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail mark read")


@router.post("/gmail/message/{message_id}/unread")
async def gmail_mark_unread(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.mark_unread(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail mark unread")


@router.post("/gmail/message/{message_id}/archive")
async def gmail_archive(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.archive_email(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail archive")


@router.post("/gmail/message/{message_id}/trash")
async def gmail_trash(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.trash_email(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail trash")


class GmailStarRequest(BaseModel):
    starred: bool = True


@router.post("/gmail/message/{message_id}/star")
async def gmail_star(
    message_id: str,
    req: GmailStarRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.star_email(
            message_id, req.starred,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail star")


@router.get("/gmail/labels")
async def gmail_list_labels(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.list_labels(
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail list labels")


@router.get("/gmail/message/{message_id}")
async def gmail_get_message(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.get_email(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail get message")


@router.get("/gmail/label/{label}")
async def gmail_label_stats(
    label: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Return total/unread count for any Gmail label (STARRED, SPAM, SENT, DRAFT, INBOX)."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.get_label_stats(
            label,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, f"Gmail label {label}")


@router.get("/gmail/stats")
async def gmail_stats(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Return unread and total inbox counts using Gmail labels API."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.get_inbox_stats(
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail stats")


@router.get("/gmail/health")
async def gmail_health(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Validate that the current user has a usable Gmail OAuth credential.

    The plugin connection flag only means OAuth was completed. This endpoint
    performs a real, read-only Gmail API call so the chat service can distinguish
    "connected" from "credential actually usable".
    """
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data.get("refresh_token") and not token_data.get("access_token"):
        raise HTTPException(401, "Gmail authorization is not available for this user")
    try:
        data = await gmail_client.get_inbox_stats(
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
        return {"connected": True, "usable": True, "total": data.get("total", 0), "unread": data.get("unread", 0)}
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 502
        if code in (401, 403):
            raise HTTPException(code, "Gmail authorization is invalid or insufficient")
        raise HTTPException(502, f"Gmail API error ({code})")
    except Exception as e:
        logger.warning("Gmail health error user=%s: %s", x_user_id, e)
        raise HTTPException(502, "Gmail API is temporarily unavailable")


@router.get("/gmail/inbox")
async def gmail_inbox(
    max_results: int = Query(default=10),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.list_inbox(
            max_results,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail inbox")


@router.get("/gmail/search")
async def gmail_search_endpoint(
    query: str = Query(default=""),
    sender: str = Query(default=""),
    subject: str = Query(default=""),
    sort: str = Query(default="latest"),
    max_results: int = Query(default=5),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Search Gmail. `query` accepts raw Gmail query syntax; sender/subject are convenience params."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.search_emails(
            query=query, sender=sender, subject=subject, sort=sort, max_results=max_results,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except httpx.HTTPStatusError as e:
        code = e.response.status_code if e.response is not None else 502
        if code in (401, 403):
            raise HTTPException(code, "Gmail authorization is invalid or insufficient")
        logger.warning("Gmail search API error user=%s status=%s detail=%s", x_user_id, code, e.response.text if e.response is not None else e)
        raise HTTPException(502, f"Gmail API error ({code})")
    except Exception as e:
        _err(e, "Gmail search")


@router.get("/gmail/inbox/page")
async def gmail_inbox_page(
    max_results: int = Query(default=10, ge=1, le=50), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.list_inbox_page(
            max_results=max_results, page_token=page_token, refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"], expires_at=token_data["expires_at"], user_id=x_user_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "gmail.list_inbox")
        if unavailable:
            return unavailable
        _err(exc, "Gmail inbox page")
    except Exception as exc:
        _err(exc, "Gmail inbox page")


def _optional_bool(value: str | bool | None, name: str = "value") -> bool | None:
    """Tri-state query flag: "" / None -> not set, true/false -> bool, anything else -> 400.

    A typed ``bool | None`` query param answers HTTP 422 to an empty string, which is what
    some HTTP clients send for an unset value; this keeps "unset" a normal input.
    """
    if value is None or isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return None
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise HTTPException(400, f"{name} must be true or false")


@router.get("/gmail/search/page")
async def gmail_search_page(
    query: str = Query(default=""), sender: str = Query(default=""), subject: str = Query(default=""),
    sort: str = Query(default="latest"), max_results: int = Query(default=20, ge=1, le=50),
    page_token: str = Query(default=""), unread: bool = Query(default=False), label: str = Query(default=""),
    after: str = Query(default=""), before: str = Query(default=""), count_only: bool = Query(default=False),
    from_filter: str = Query(default="", alias="from"), to_filter: str = Query(default="", alias="to"),
    has_attachment: str = Query(default=""),
    include_body: bool = Query(default=True),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        result = await gmail_client.search_emails_page(
            sender=sender, subject=subject, query=query, sort=sort, max_results=max_results,
            page_token=page_token, unread=unread, label=label, after=after, before=before,
            from_filter=from_filter, to_filter=to_filter, has_attachment=_optional_bool(has_attachment, "has_attachment"),
            count_only=count_only,
            refresh_token=token_data["refresh_token"], access_token=token_data["access_token"],
            expires_at=token_data["expires_at"], user_id=x_user_id, include_body=include_body,
        )
        skipped = result.get("skipped_missing_ids", []) if isinstance(result, dict) else []
        if skipped:
            result["skipped_missing_ids"] = skipped
        return result
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "gmail.search_emails")
        if unavailable:
            return unavailable
        _err(exc, "Gmail search page")
    except Exception as exc:
        _err(exc, "Gmail search page")


@router.get("/gmail/threads/search/page")
async def gmail_threads_search_page(
    query: str = Query(default="in:anywhere"),
    max_results: int = Query(default=20, ge=1, le=50),
    page_token: str = Query(default=""),
    min_messages: int = Query(default=3, ge=2, le=100),
    unread: bool = Query(default=False), label: str = Query(default=""),
    after: str = Query(default=""), before: str = Query(default=""),
    from_filter: str = Query(default="", alias="from"), to_filter: str = Query(default="", alias="to"),
    subject_filter: str = Query(default="", alias="subject"), has_attachment: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Search unique Gmail conversations, filtered by minimum message count."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.search_conversations_page(
            query=query, max_results=max_results, page_token=page_token, min_messages=min_messages,
            unread=unread, label=label, after=after, before=before,
            from_filter=from_filter, to_filter=to_filter, subject_filter=subject_filter,
            has_attachment=_optional_bool(has_attachment, "has_attachment"),
            refresh_token=token_data["refresh_token"], access_token=token_data["access_token"],
            expires_at=token_data["expires_at"], user_id=x_user_id,
        )
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "gmail.search_threads")
        if unavailable:
            return unavailable
        _err(exc, "Gmail thread search")
    except Exception as exc:
        _err(exc, "Gmail thread search")


@router.get("/gmail/labels/page")
async def gmail_labels_page(
    limit: int = Query(default=100, ge=1, le=100), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.list_labels_page(
            limit=limit, page_token=page_token, refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"], expires_at=token_data["expires_at"], user_id=x_user_id,
        )
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "gmail.list_labels")
        if unavailable:
            return unavailable
        _err(exc, "Gmail labels page")
    except Exception as exc:
        _err(exc, "Gmail labels page")


@router.get("/gmail/profile")
async def gmail_get_profile(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Read the authenticated Gmail identity and mailbox profile."""
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.get_profile(
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "gmail.get_profile")
        if unavailable:
            return unavailable
        _err(exc, "Gmail profile")
    except Exception as exc:
        _err(exc, "Gmail profile")


@router.get("/gmail/thread/{thread_id}")
async def gmail_get_thread(
    thread_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.get_thread(
            thread_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail thread")


@router.post("/gmail/send")
async def gmail_send(
    req: GmailSendRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        return await gmail_client.send_email(
            req.to, req.subject, req.body,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail send")


@router.get("/gmail/drafts")
async def gmail_list_drafts(
    query: str = Query(default=""),
    max_results: int = Query(default=20, ge=1, le=50),
    page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not configured")
    try:
        result = await gmail_client.list_drafts(
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
            query=query,
            max_results=max_results,
            page_token=page_token,
        )
        skipped = result.get("skipped_missing_ids", []) if isinstance(result, dict) else []
        if skipped:
            result["skipped_missing_ids"] = skipped
        return result
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        _err(e, "Gmail drafts")


@router.post("/gmail/draft")
async def gmail_draft(
    req: GmailSendRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not connected")
    try:
        return await gmail_client.create_draft(
            req.to, req.subject, req.body,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail draft")


@router.put("/gmail/draft/{draft_id}")
async def gmail_update_draft(
    draft_id: str,
    req: GmailSendRequest,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not connected")
    try:
        return await gmail_client.update_draft(
            draft_id, req.to, req.subject, req.body,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail draft update")


@router.delete("/gmail/draft/{draft_id}")
async def gmail_delete_draft(
    draft_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not connected")
    try:
        return await gmail_client.delete_draft(
            draft_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail draft delete")


@router.delete("/gmail/message/{message_id}")
async def gmail_delete_message(
    message_id: str,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    token_data = await _resolve_gmail_token(x_user_id, x_internal_secret)
    if not token_data["refresh_token"]:
        raise HTTPException(400, "Gmail not connected")
    try:
        return await gmail_client.delete_email_permanently(
            message_id,
            refresh_token=token_data["refresh_token"],
            access_token=token_data["access_token"],
            expires_at=token_data["expires_at"],
            user_id=x_user_id,
        )
    except Exception as e:
        _err(e, "Gmail permanent delete")


# ── Google Calendar OAuth ─────────────────────────────────────────────────────

_GCAL_SCOPES = " ".join([
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
])

_GCAL_API = "https://www.googleapis.com/calendar/v3"


@router.get("/google_cal/auth")
async def google_cal_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    if not settings.GMAIL_CLIENT_ID:
        raise HTTPException(400, "GMAIL_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    verifier, challenge = _pkce_pair()
    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, verifier, user_id)

    params = {
        "client_id":             settings.GMAIL_CLIENT_ID,
        "redirect_uri":          settings.GOOGLE_CAL_REDIRECT_URI,
        "response_type":         "code",
        "scope":                 _GCAL_SCOPES,
        "access_type":           "offline",
        "prompt":                "consent",
        "state":                 state,
        "code_challenge":        challenge,
        "code_challenge_method": "S256",
    }
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/google_cal/callback")
async def google_cal_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    frontend = settings.FRONTEND_URL

    if error:
        return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason=invalid_state")

    verifier, user_id = pkce

    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=15.0) as c:
        exchange_payload: dict = {
            "code":          code,
            "client_id":     settings.GMAIL_CLIENT_ID,
            "redirect_uri":  settings.GOOGLE_CAL_REDIRECT_URI,
            "grant_type":    "authorization_code",
            "code_verifier": verifier,
        }
        if settings.GMAIL_CLIENT_SECRET:
            exchange_payload["client_secret"] = settings.GMAIL_CLIENT_SECRET

        r = await c.post(_GOOGLE_TOKEN_URL, data=exchange_payload)
        if r.status_code != 200:
            logger.error("Google Cal token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason=token_exchange_failed")
        tokens = r.json()

    access_token  = tokens.get("access_token", "")
    refresh_token = tokens.get("refresh_token", "")
    expires_in    = int(tokens.get("expires_in", 0))
    scopes        = tokens.get("scope", "")

    if not refresh_token:
        return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason=no_refresh_token")

    # Store token under provider "google_cal"
    from datetime import datetime, timedelta, timezone as _tz
    expires_at = (datetime.now(_tz.utc) + timedelta(seconds=expires_in)).isoformat() if expires_in else None
    if not await _user_store_token(user_id, "google_cal", access_token, refresh_token, expires_at, scopes):
        return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason=storage_failed")

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "google_cal", is_active=True)
    except Exception as e:
        logger.warning("Google Cal OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)
        return RedirectResponse(f"{frontend}?plugin_error=google_cal&reason=connection_registration_failed")

    return RedirectResponse(f"{frontend}?plugin_connected=google_cal")


async def _resolve_gcal_token(user_id: str, internal_secret: str) -> dict:
    """Return {access_token, refresh_token, expires_at} for google_cal.
    Only works for users who have explicitly connected Google Calendar."""
    if user_id and _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        # Check if user has explicitly connected Google Calendar
        try:
            from package.app.managers.connections import get_user_connections
            user_connections = await get_user_connections(user_id)
            if not user_connections.get("google_cal", False):
                logger.debug("Google Calendar not connected for user=%s", user_id)
                return {"refresh_token": "", "access_token": "", "expires_at": None}
        except Exception as e:
            logger.warning("Failed to check Google Calendar connection status user=%s err=%s", user_id, e)
            return {"refresh_token": "", "access_token": "", "expires_at": None}
        
        try:
            data = await _user_get_token(user_id, "google_cal")
            if data.get("refresh_token"):
                return {
                    "refresh_token": data.get("refresh_token", ""),
                    "access_token":  data.get("access_token", ""),
                    "expires_at":    data.get("expires_at"),
                }
        except Exception as e:
            logger.warning("_resolve_gcal_token failed user=%s err=%s", user_id, e)
    return {"refresh_token": "", "access_token": "", "expires_at": None}


# ── Shared Google / Teams token-refresh helper ───────────────────────────────

import asyncio as _asyncio
_REFRESH_LOCKS: dict[str, _asyncio.Lock] = {}


def _refresh_lock(user_id: str, provider: str) -> _asyncio.Lock:
    key = f"{user_id}:{provider}"
    if key not in _REFRESH_LOCKS:
        _REFRESH_LOCKS[key] = _asyncio.Lock()
    return _REFRESH_LOCKS[key]


def _release_refresh_lock(user_id: str, provider: str) -> None:
    """Remove the lock entry when no other coroutine is waiting on it."""
    key = f"{user_id}:{provider}"
    lock = _REFRESH_LOCKS.get(key)
    if lock is not None and not lock.locked():
        _REFRESH_LOCKS.pop(key, None)


async def _refresh_oauth_token(
    *,
    user_id: str,
    provider: str,
    provider_label: str,
    token_url: str,
    http_client_key: str,
    client_id: str,
    client_secret: str,
    scopes: str,
    refresh_token: str,
    access_token: str,
    expires_at_str: str | None,
) -> str:
    """Shared refresh logic for Google (Cal/Drive) and Teams.

    - Refreshes 60 s before expiry.
    - 400/401 invalid_grant → grant_revoked, mark inactive, raise HTTP 401.
    - 400/401 invalid_client/unauthorized_client → configuration_error, mark inactive, raise HTTP 503.
    - 400/401 other/unparseable → grant_revoked (safe default), mark inactive, raise HTTP 401.
    - 5xx or timeout → temporarily_unavailable, connection stays active, raise HTTP 503.
    - Per-user per-provider asyncio lock prevents concurrent double-refresh within one process.
    - Generation counter prevents stale cross-process failure writes from overwriting reconnects.
    """
    from datetime import datetime, timezone as _tz, timedelta

    needs_refresh = not access_token
    if expires_at_str and not needs_refresh:
        try:
            exp = datetime.fromisoformat(expires_at_str)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=_tz.utc)
            needs_refresh = datetime.now(_tz.utc) >= exp - timedelta(seconds=60)
        except Exception:
            needs_refresh = True

    if needs_refresh:
        if not refresh_token:
            try:
                from package.app.managers.connections import set_user_connection
                await set_user_connection(
                    user_id, provider, is_active=False,
                    auth_failure_reason="no_refresh_token",
                )
            except Exception:
                pass
            raise HTTPException(401, f"{provider_label} authorization expired; reconnect from the Plugins page")

        # Read generation before entering the lock so the conditional failure
        # write can detect a reconnect that happened during the refresh.
        from package.app.managers.connections import read_connection_generation
        observed_generation = await read_connection_generation(user_id, provider)

        async with _refresh_lock(user_id, provider):
            # Re-check after acquiring lock — another coroutine may have refreshed already
            try:
                fresh = await _user_get_token(user_id, provider)
                fresh_exp_str = fresh.get("expires_at")
                if fresh.get("access_token") and fresh_exp_str:
                    try:
                        exp2 = datetime.fromisoformat(fresh_exp_str)
                        if exp2.tzinfo is None:
                            exp2 = exp2.replace(tzinfo=_tz.utc)
                        if datetime.now(_tz.utc) < exp2 - timedelta(seconds=60):
                            return fresh["access_token"]
                    except Exception:
                        pass
            except Exception:
                pass

            try:
                async with pooled_request_client(http_client_key, timeout=10.0) as c:
                    r = await c.post(token_url, data={
                        "client_id":     client_id,
                        "client_secret": client_secret,
                        "refresh_token": refresh_token,
                        "grant_type":    "refresh_token",
                    })
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                logger.warning("_refresh_oauth_token: network error provider=%s user=%s err=%s", provider, user_id, type(exc).__name__)
                try:
                    from package.app.managers.connections import set_user_connection
                    await set_user_connection(
                        user_id, provider, is_active=True,
                        auth_failure_reason="network_error",
                        observed_generation=observed_generation,
                    )
                except Exception:
                    pass
                raise HTTPException(503, f"{provider_label} is temporarily unavailable; try again shortly")

            if r.status_code in (400, 401):
                # Inspect body to distinguish revoked grant from app config errors.
                _CONFIG_CODES = {"invalid_client", "unauthorized_client", "invalid_request"}
                try:
                    err_code = r.json().get("error", "")
                except Exception:
                    err_code = ""
                if err_code in _CONFIG_CODES:
                    logger.warning("_refresh_oauth_token: config error provider=%s user=%s code=%s", provider, user_id, err_code)
                    try:
                        from package.app.managers.connections import set_user_connection
                        await set_user_connection(
                            user_id, provider, is_active=False,
                            auth_failure_reason="configuration_error",
                            observed_generation=observed_generation,
                        )
                    except Exception as e:
                        logger.warning("_refresh_oauth_token: failed to persist config_error provider=%s user=%s err=%s", provider, user_id, e)
                    raise HTTPException(503, f"{provider_label} is unavailable due to a configuration issue; contact your administrator")
                else:
                    logger.warning("_refresh_oauth_token: grant revoked provider=%s user=%s status=%s code=%s", provider, user_id, r.status_code, err_code)
                    try:
                        from package.app.managers.connections import set_user_connection
                        await set_user_connection(
                            user_id, provider, is_active=False,
                            auth_failure_reason="grant_revoked",
                            observed_generation=observed_generation,
                        )
                    except Exception as e:
                        logger.warning("_refresh_oauth_token: failed to mark inactive provider=%s user=%s err=%s", provider, user_id, e)
                    raise HTTPException(401, f"{provider_label} authorization expired; reconnect from the Plugins page")

            if r.status_code >= 500:
                logger.warning("_refresh_oauth_token: provider 5xx provider=%s user=%s status=%s", provider, user_id, r.status_code)
                try:
                    from package.app.managers.connections import set_user_connection
                    await set_user_connection(
                        user_id, provider, is_active=True,
                        auth_failure_reason="provider_5xx",
                        observed_generation=observed_generation,
                    )
                except Exception:
                    pass
                raise HTTPException(503, f"{provider_label} is temporarily unavailable; try again shortly")

            new_tokens = r.json()
            access_token = new_tokens.get("access_token", "")
            if not access_token:
                raise HTTPException(503, f"{provider_label} is temporarily unavailable; try again shortly")

            # Microsoft returns a new refresh_token on every refresh; Google does not.
            # Keep the existing one for providers that omit it; never store an empty value.
            new_refresh = new_tokens.get("refresh_token") or refresh_token

            new_expires_at = (
                datetime.now(_tz.utc) + timedelta(seconds=int(new_tokens.get("expires_in", 3600)))
            ).isoformat()
            try:
                await _user_store_token(user_id, provider, access_token, new_refresh or None, new_expires_at, scopes)
            except Exception as e:
                logger.warning("_refresh_oauth_token: failed to persist token provider=%s user=%s err=%s", provider, user_id, e)

        _release_refresh_lock(user_id, provider)

    if not access_token:
        raise HTTPException(401, f"{provider_label} authorization expired; reconnect from the Plugins page")
    return access_token


async def _gcal_access_token(user_id: str, internal_secret: str) -> str:
    """Return a valid Google Calendar access token, refreshing if needed."""
    token_data = await _resolve_gcal_token(user_id, internal_secret)
    if not token_data.get("refresh_token"):
        raise HTTPException(401, "Google Calendar not connected")
    return await _refresh_oauth_token(
        user_id=user_id,
        provider="google_cal",
        provider_label="Google Calendar",
        token_url=_GOOGLE_TOKEN_URL,
        http_client_key=GOOGLE_CAL_CLIENT,
        client_id=settings.GMAIL_CLIENT_ID,
        client_secret=settings.GMAIL_CLIENT_SECRET,
        scopes=_GCAL_SCOPES,
        refresh_token=token_data["refresh_token"],
        access_token=token_data.get("access_token", ""),
        expires_at_str=token_data.get("expires_at"),
    )


@router.get("/google_cal/events")
async def google_cal_list_events(
    max_results: int = Query(default=10),
    time_min: str = Query(default=""),
    time_max: str = Query(default=""),
    calendar_id: str = Query(default="primary"),
    q: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    try:
        return await google_cal_client.list_events(
            access_token=access_token, max_results=max_results,
            time_min=time_min or None, time_max=time_max or None,
            calendar_id=calendar_id, q=q,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        unavailable = _permission_capability_result(exc, "google_calendar.list_events")
        if unavailable:
            return unavailable
        if code == 403:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar was not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        raise HTTPException(502 if code >= 500 else code, "Google Calendar is temporarily unavailable" if code >= 500 else "Google Calendar request was rejected") from exc


@router.get("/google_cal/events/page")
async def google_cal_list_events_page(
    max_results: int = Query(default=10, ge=1, le=2500), time_min: str = Query(default=""),
    time_max: str = Query(default=""), page_token: str = Query(default=""),
    user_timezone: str = Query(default=""), calendar_id: str = Query(default="primary"),
    q: str = Query(default=""), count_only: bool = Query(default=False),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    try:
        return await google_cal_client.list_events_page(
            access_token=access_token, max_results=max_results,
            time_min=time_min or None, time_max=time_max or None,
            page_token=page_token, user_timezone=user_timezone,
            calendar_id=calendar_id, q=q,
            count_only=count_only,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "google_calendar.list_events")
        if unavailable:
            return unavailable
        code = exc.response.status_code if exc.response is not None else 502
        if code == 403:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar or calendar event was not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code >= 500:
            raise HTTPException(502, "Google Calendar is temporarily unavailable") from exc
        raise HTTPException(code, "Google Calendar request was rejected") from exc


@router.get("/google_cal/calendars/page")
async def google_cal_list_calendars_page(
    max_results: int = Query(default=100, ge=1, le=250), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    try:
        return await google_cal_client.list_calendars_page(
            access_token=access_token, max_results=max_results, page_token=page_token,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "google_calendar.list_calendars")
        if unavailable:
            return unavailable
        code = exc.response.status_code if exc.response is not None else 502
        if code == 403:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar list was not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        raise HTTPException(502 if code >= 500 else code, "Google Calendar is temporarily unavailable" if code >= 500 else "Google Calendar request was rejected") from exc


@router.get("/google_cal/event/{event_id}")
async def google_cal_get_event(
    event_id: str, calendar_id: str = Query(default="primary"),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    try:
        return await google_cal_client.get_event(event_id, access_token, calendar_id=calendar_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "google_calendar.get_event")
        if unavailable:
            return unavailable
        code = exc.response.status_code if exc.response is not None else 502
        if code == 403:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar event was not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        if code >= 500:
            raise HTTPException(502, "Google Calendar is temporarily unavailable") from exc
        raise HTTPException(code, "Google Calendar request was rejected") from exc


@router.post("/google_cal/events")
async def google_cal_create_event(
    request: Request,
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Calendar event must be a JSON object")
    timezone_name = str(body.pop("timezone", "") or "").strip()
    try:
        # Keep all Calendar writes on the same normalization path. In particular,
        # naive local wall times become RFC3339 datetimes with an explicit offset.
        body = google_cal_client.normalize_event_times(body, timezone_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    async with pooled_request_client(GOOGLE_CAL_CLIENT, timeout=10.0) as c:
        r = await c.post(
            f"{_GCAL_API}/calendars/primary/events",
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
            json=body,
        )
    if r.status_code not in (200, 201):
        provider_message = ""
        try:
            payload = r.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                provider_message = str(error.get("message") or "")
                details = error.get("errors")
                if not provider_message and isinstance(details, list):
                    provider_message = next(
                        (str(item.get("message") or "") for item in details if isinstance(item, dict) and item.get("message")),
                        "",
                    )
        except (ValueError, TypeError):
            provider_message = ""
        provider_message = " ".join(provider_message.split())[:240]
        safe_detail = provider_message or f"Provider rejected the request (HTTP {r.status_code})."
        logger.warning(
            "google_cal_create_event_rejected status=%d reason=%s",
            r.status_code, safe_detail[:160],
        )
        raise HTTPException(r.status_code, f"Google Calendar rejected the event: {safe_detail}")
    return r.json()


@router.patch("/google_cal/events/{event_id}")
async def google_cal_update_event(
    event_id: str,
    request: Request,
    calendar_id: str = Query(default="primary"),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Event update must be a JSON object")
    timezone_name = str(body.pop("timezone", "") or "").strip()
    try:
        return await google_cal_client.patch_event(
            event_id, body, access_token, calendar_id=calendar_id, timezone_name=timezone_name,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        if code in (401, 403):
            raise HTTPException(code, "Google Calendar permission is insufficient; reconnect Google Calendar") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar event was not found") from exc
        raise HTTPException(502 if code >= 500 else code, "Google Calendar update was rejected") from exc


@router.delete("/google_cal/events/{event_id}")
async def google_cal_delete_event(
    event_id: str,
    calendar_id: str = Query(default="primary"),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gcal_access_token(x_user_id, x_internal_secret)
    try:
        return await google_cal_client.delete_event(
            event_id, access_token, calendar_id=calendar_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        if code in (401, 403):
            raise HTTPException(code, "Google Calendar permission is insufficient; reconnect Google Calendar") from exc
        if code == 404:
            raise HTTPException(404, "Google Calendar event was not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Calendar rate limit reached; try again shortly") from exc
        raise HTTPException(502 if code >= 500 else code, "Google Calendar deletion was rejected") from exc


# ── Google Drive OAuth ────────────────────────────────────────────────────────

_GDRIVE_SCOPES = " ".join([
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    # WhiteLotus lists and manages arbitrary existing Drive resources, including
    # permission changes. drive.file alone is limited to files opened/created via
    # this app or explicitly shared through a Picker; drive.readonly is read-only.
    # The broad drive scope is restricted and requires explicit user consent and
    # the applicable Google OAuth verification for public deployments.
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
])

_GDRIVE_API = "https://www.googleapis.com/drive/v3"


@router.get("/google_drive/auth")
async def google_drive_oauth_start(token: str = Query(default=""), code: str = Query(default="")):
    if not settings.GMAIL_CLIENT_ID:
        raise HTTPException(400, "GMAIL_CLIENT_ID not configured")
    if not token and not code:
        raise HTTPException(400, "Missing auth parameter")

    user_id = await _resolve_user_from_auth_param(token=token, code=code)
    if not user_id:
        raise HTTPException(400, "Could not identify user from token")

    verifier, challenge = _pkce_pair()
    state = base64.urlsafe_b64encode(_os.urandom(16)).rstrip(b"=").decode()
    await _pkce_store_set(state, verifier, user_id)

    params = {
        "client_id":             settings.GMAIL_CLIENT_ID,
        "redirect_uri":          settings.GOOGLE_DRIVE_REDIRECT_URI,
        "response_type":         "code",
        "scope":                 _GDRIVE_SCOPES,
        "access_type":           "offline",
        "prompt":                "consent",
        "state":                 state,
        "code_challenge":        challenge,
        "code_challenge_method": "S256",
    }
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}")


@router.get("/google_drive/callback")
async def google_drive_oauth_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    frontend = settings.FRONTEND_URL

    if error:
        return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason={urllib.parse.quote(error)}")

    pkce = await _pkce_store_pop(state)
    if not pkce:
        return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason=invalid_state")

    verifier, user_id = pkce

    async with pooled_request_client(GOOGLE_DRIVE_CLIENT, timeout=15.0) as c:
        exchange_payload: dict = {
            "code":          code,
            "client_id":     settings.GMAIL_CLIENT_ID,
            "redirect_uri":  settings.GOOGLE_DRIVE_REDIRECT_URI,
            "grant_type":    "authorization_code",
            "code_verifier": verifier,
        }
        if settings.GMAIL_CLIENT_SECRET:
            exchange_payload["client_secret"] = settings.GMAIL_CLIENT_SECRET

        r = await c.post(_GOOGLE_TOKEN_URL, data=exchange_payload)
        if r.status_code != 200:
            logger.error("Google Drive token exchange failed: %s", r.text)
            return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason=token_exchange_failed")
        tokens = r.json()

    access_token  = tokens.get("access_token", "")
    refresh_token = tokens.get("refresh_token", "")
    expires_in    = int(tokens.get("expires_in", 0))
    scopes        = tokens.get("scope", "")

    if not refresh_token:
        return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason=no_refresh_token")

    from datetime import datetime, timedelta, timezone as _tz
    expires_at = (datetime.now(_tz.utc) + timedelta(seconds=expires_in)).isoformat() if expires_in else None
    if not await _user_store_token(user_id, "google_drive", access_token, refresh_token, expires_at, scopes):
        return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason=storage_failed")

    try:
        from package.app.managers.connections import set_user_connection
        await set_user_connection(user_id, "google_drive", is_active=True)
    except Exception as e:
        logger.warning("Google Drive OAuth: failed to write plugin_connections user=%s err=%s", user_id, e)
        return RedirectResponse(f"{frontend}?plugin_error=google_drive&reason=connection_registration_failed")

    return RedirectResponse(f"{frontend}?plugin_connected=google_drive")


async def _gdrive_access_token(user_id: str, internal_secret: str) -> str:
    """Return a valid Google Drive access token, refreshing if needed."""
    if not user_id or not _secret_ok(internal_secret, settings.INTERNAL_SECRET):
        raise HTTPException(401, "Google Drive not connected")
    try:
        from package.app.managers.connections import get_user_connections
        user_connections = await get_user_connections(user_id)
    except Exception as e:
        logger.warning("_gdrive_access_token: connection check failed user=%s err=%s", user_id, e)
        raise HTTPException(401, "Google Drive not connected")
    if not user_connections.get("google_drive", False):
        raise HTTPException(401, "Google Drive not connected")
    try:
        token_data = await _user_get_token(user_id, "google_drive") or {}
    except Exception as e:
        logger.warning("_gdrive_access_token: token fetch failed user=%s err=%s", user_id, e)
        raise HTTPException(401, "Google Drive not connected")
    if not token_data.get("refresh_token"):
        raise HTTPException(401, "Google Drive not connected")
    return await _refresh_oauth_token(
        user_id=user_id,
        provider="google_drive",
        provider_label="Google Drive",
        token_url=_GOOGLE_TOKEN_URL,
        http_client_key=GOOGLE_DRIVE_CLIENT,
        client_id=settings.GMAIL_CLIENT_ID,
        client_secret=settings.GMAIL_CLIENT_SECRET,
        scopes=_GDRIVE_SCOPES,
        refresh_token=token_data["refresh_token"],
        access_token=token_data.get("access_token", ""),
        expires_at_str=token_data.get("expires_at"),
    )


@router.get("/google_drive/files")
async def google_drive_list_files(
    query:       str = Query(default=""),
    max_results: int = Query(default=20),
    x_user_id:          str = Header(default="", alias="X-User-Id"),
    x_internal_secret:  str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        result = await google_drive_client.list_files_page(
            access_token, query=query, limit=max_results,
            fields="nextPageToken,files(id,name,mimeType,modifiedTime,size,webViewLink,owners)",
        )
        return result["items"]
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive files")


@router.get("/google_drive/file/{file_id}")
async def google_drive_get_file(
    file_id: str,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.get_file(file_id, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive get file")


@router.get("/google_drive/search")
async def google_drive_search(
    q:           str = Query(...),
    max_results: int = Query(default=10),
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.search_files(q, access_token, max_results)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive search")


# ── Google Drive extended routes ──────────────────────────────────────────────

@router.get("/google_drive/files/page")
async def google_drive_files_page(
    query: str = Query(default=""), text: str = Query(default=""), file_type: str = Query(default=""),
    after: str = Query(default=""), before: str = Query(default=""),
    shared_with_me: bool = Query(default=False), starred: bool = Query(default=False), folder_id: str = Query(default=""),
    limit: int = Query(default=20, ge=1, le=1000), page_token: str = Query(default=""),
    count_only: bool = Query(default=False),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.list_files_page(
            access_token, query=query, text=text, file_type=file_type, modified_after=after,
            modified_before=before, shared_with_me=shared_with_me, starred=starred,
            folder_id=folder_id, limit=limit, page_token=page_token,
            count_only=count_only,
        )
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "google_drive.search_files")
        if unavailable:
            return unavailable
        _err(exc, "Google Drive files page")
    except Exception as exc:
        _err(exc, "Google Drive files page")


@router.get("/google_drive/permissions/page")
async def google_drive_permissions_page(
    file_id: str = Query(...), limit: int = Query(default=100, ge=1, le=100), page_token: str = Query(default=""),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.list_permissions_page(file_id, access_token, limit, page_token)
    except CapabilityNotAvailable as exc:
        return exc.as_result()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        unavailable = _permission_capability_result(exc, "google_drive.list_permissions")
        if unavailable:
            return unavailable
        _err(exc, "Google Drive permissions page")
    except Exception as exc:
        _err(exc, "Google Drive permissions page")


@router.post("/google_drive/files/create")
async def google_drive_create_file(
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    try:
        return await google_drive_client.create_file(body, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive create file")


@router.patch("/google_drive/file/{file_id}")
async def google_drive_update_file(
    file_id: str,
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    try:
        return await google_drive_client.update_file(file_id, body, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive update file")


@router.put("/google_drive/file/{file_id}/content")
async def google_drive_update_file_content(
    file_id: str,
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    if not isinstance(body, dict) or not isinstance(body.get("content"), str):
        raise HTTPException(400, "Body must contain a string 'content'")
    mime_type = str(body.get("mime_type") or "text/plain")
    try:
        return await google_drive_client.update_file_content(file_id, body["content"], access_token, mime_type=mime_type)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401, 403):
            raise HTTPException(code, "Google Drive permission is insufficient for this file") from exc
        if code == 404:
            raise HTTPException(404, "Google Drive file was not found") from exc
        raise HTTPException(502 if code >= 500 else code, "Google Drive content update was rejected") from exc
    except Exception as exc:
        _err(exc, "Google Drive update content")


@router.post("/google_drive/file/{file_id}/copy")
async def google_drive_copy_file(
    file_id: str,
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    try:
        return await google_drive_client.copy_file(file_id, body, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive copy file")


@router.patch("/google_drive/file/{file_id}/move")
async def google_drive_move_file(
    file_id: str,
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    folder_id = body.get("folder_id", "")
    if not folder_id:
        raise HTTPException(400, "folder_id required")
    try:
        return await google_drive_client.move_file(file_id, folder_id, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive move file")


@router.get("/google_drive/file/{file_id}/permissions")
async def google_drive_list_permissions(
    file_id: str,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.list_permissions(file_id, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive list permissions")


def _google_drive_permission_failure(exc: httpx.HTTPStatusError) -> tuple[int, str, str]:
    """Classify Drive permission-create failures without leaking provider payloads."""
    response = exc.response
    error_obj: dict = {}
    try:
        body = response.json()
        candidate = body.get("error", {}) if isinstance(body, dict) else {}
        error_obj = candidate if isinstance(candidate, dict) else {}
    except Exception:
        pass
    errors = error_obj.get("errors") if isinstance(error_obj.get("errors"), list) else []
    reasons = {
        str(item.get("reason") or "").casefold()
        for item in errors if isinstance(item, dict)
    }
    provider_status = str(error_obj.get("status") or "").casefold()
    provider_message = str(error_obj.get("message") or "").casefold()
    combined = " ".join([provider_status, provider_message, *reasons])

    if any(token in combined for token in (
        "ratelimitexceeded", "userratelimitexceeded", "quotaexceeded", "resource_exhausted",
    )):
        return 429, "rate_limited", "Google Drive is rate-limiting permission changes. Wait and retry once the limit resets."
    if (
        "access_token_scope_insufficient" in combined
        or "insufficientpermissions" in reasons
        or "autherror" in reasons
    ):
        return 403, "missing_oauth_scope", (
            "The connected Google Drive authorization lacks the scope needed to manage sharing on this file. "
            "Reconnect Google Drive and grant the requested Drive access, then retry."
        )
    if "insufficientfilepermissions" in reasons:
        return 403, "file_permission_denied", (
            "Google Drive denied this permission change because the connected account cannot manage sharing "
            "for this file. Ask the file owner or a Workspace administrator to grant sharing rights. "
            "Changing the recipient's reader/writer role will not fix the caller's missing permission."
        )
    if any(token in combined for token in (
        "domainpolicy", "cannotshareacrossdomains", "sharingdisabled", "teamdrivemembershiprequired",
    )):
        return 403, "workspace_sharing_policy", (
            "Google Workspace policy prevents this sharing change. Ask the Workspace administrator or file owner to review the sharing restrictions."
        )
    return 403, "share_permission_denied", (
        "Google Drive refused to create the sharing permission. Verify that the connected account can manage sharing on this file and that Workspace sharing policies allow the recipient."
    )


@router.post("/google_drive/file/{file_id}/permissions")
async def google_drive_create_permission(
    file_id: str,
    request: Request,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    body = await request.json()
    try:
        return await google_drive_client.create_permission(file_id, body, access_token)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in {403, 429}:
            status_code, error_code, message = _google_drive_permission_failure(exc)
            raise HTTPException(
                status_code,
                detail={"code": error_code, "message": message},
            ) from exc
        if exc.response.status_code == 401:
            raise HTTPException(401, "Google Drive authorization expired; reconnect Google Drive") from exc
        if exc.response.status_code == 404:
            raise HTTPException(404, "Google Drive file not found") from exc
        raise HTTPException(502, "Google Drive permission service is temporarily unavailable") from exc
    except Exception as exc:
        _err(exc, "Google Drive create permission")


@router.delete("/google_drive/file/{file_id}/permissions/{permission_id}")
async def google_drive_delete_permission(
    file_id:       str,
    permission_id: str,
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.delete_permission(file_id, permission_id, access_token)
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, "Google Drive error") from exc
    except Exception as exc:
        _err(exc, "Google Drive delete permission")


@router.get("/google_drive/file/{file_id}/content")
async def google_drive_read_file_content(
    file_id: str,
    max_chars: int = Query(default=20000, ge=1, le=100000),
    x_user_id:         str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Export or download a file's text content. Supports Google Docs/Sheets/Slides and plain text files."""
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.read_file_content(file_id, access_token, max_chars)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 400:
            raise HTTPException(400, "Invalid Google Drive read request") from exc
        if code == 401:
            raise HTTPException(401, "Google Drive authorization expired; reconnect Google Drive") from exc
        if code == 403:
            raise HTTPException(403, "Google Drive access to this file is denied") from exc
        if code == 404:
            raise HTTPException(404, "Google Drive file not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Drive rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Google Drive provider is temporarily unavailable") from exc
    except Exception as exc:
        _err(exc, "Google Drive read content")


@router.get("/google_drive/spreadsheet/{file_id}/values")
async def google_drive_read_spreadsheet_range(
    file_id: str,
    sheet: str = Query(..., min_length=1, max_length=200),
    a1_range: str = Query(..., min_length=1, max_length=80),
    x_user_id: str = Header(default="", alias="X-User-Id"),
    x_internal_secret: str = Header(default="", alias="X-Internal-Secret"),
):
    """Read a bounded Google Sheets range; Drive's existing drive.readonly scope permits this."""
    access_token = await _gdrive_access_token(x_user_id, x_internal_secret)
    try:
        return await google_drive_client.read_spreadsheet_range(file_id, sheet, a1_range, access_token)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 400:
            raise HTTPException(400, "Invalid Google Sheets range or spreadsheet ID") from exc
        if code == 401:
            raise HTTPException(401, "Google Drive authorization expired; reconnect Google Drive") from exc
        if code == 403:
            # Distinguish missing OAuth scope from ordinary file-level permission denial.
            try:
                body = exc.response.json()
                errors = (body.get("error") or {}).get("errors") or []
                reasons = {str(item.get("reason", "")) for item in errors if isinstance(item, dict)}
            except Exception:
                reasons = set()
            if reasons.intersection({"insufficientPermissions", "authError"}):
                return {
                    "capability_not_available": True,
                    "capability": "google_drive.read_spreadsheet_range",
                    "reason": (
                        "This connection lacks the required Google read scope. Reconnect Google Drive "
                        "with https://www.googleapis.com/auth/drive.readonly or "
                        "https://www.googleapis.com/auth/spreadsheets.readonly."
                    ),
                }
            raise HTTPException(403, "Access to this spreadsheet is denied") from exc
        if code == 404:
            raise HTTPException(404, "Google spreadsheet not found") from exc
        if code == 429:
            raise HTTPException(429, "Google Sheets rate limit reached; retry shortly") from exc
        raise HTTPException(502, "Google Sheets provider is temporarily unavailable") from exc
    except Exception as exc:
        _err(exc, "Google Drive spreadsheet range read")