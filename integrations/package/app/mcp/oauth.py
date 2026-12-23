"""
MCP OAuth 2.1 Authorization Server

Claude discovers this server via:
  GET /.well-known/oauth-protected-resource  →  authorization_servers: [MCP_SERVER_URL]
  GET /.well-known/oauth-authorization-server  →  authorization_endpoint, token_endpoint

Flow:
  1. Claude → GET /oauth/authorize?redirect_uri=https://claude.ai/...&state=X&code_challenge=Y
  2. This server stores Claude's params, redirects browser → Google OAuth
  3. Google → GET /oauth/google/callback?code=Z
  4. This server exchanges the code with Google, reads the VERIFIED Google email,
     and maps it to an existing NexesisAI account (never auto-creates accounts).
     The Google tokens are stored server-side for that user (never sent to the client).
  5. This server mints its OWN short-lived JWT for that user, stores it behind an
     opaque single-use code, and → 302 → Claude's redirect_uri?code=opaque&state=X
  6. Claude → POST /oauth/token { code=opaque, code_verifier=... } (PKCE verified)
  7. This server returns { access_token: <NexesisAI JWT>, token_type: "Bearer" }
"""
from __future__ import annotations
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
import urllib.parse

import httpx
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from package.app.managers.cache import oauth_state_set, oauth_state_pop, oauth_code_set, oauth_code_pop
from package.app.settings import settings
from sharedlib.http_client import GMAIL_CLIENT, pooled_request_client

logger = logging.getLogger(__name__)
router = APIRouter()

_GOOGLE_AUTH_URL  = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

_GMAIL_SCOPES = " ".join([
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.modify",
])

# All state stored in Redis — survives container restarts


def _google_callback_url() -> str:
    """Redirect URI for the MCP OAuth flow — registered in Google Console."""
    return settings.GMAIL_MCP_REDIRECT_URI or f"{settings.MCP_SERVER_URL}/oauth/google/callback"


# ── Request validation (security) ─────────────────────────────────────────────
# redirect_uri MUST exactly match a pre-registered URI. Never redirect to an
# unregistered URI: it would let an attacker receive the authorization code.
_PKCE_CHALLENGE_RE = re.compile(r"^[A-Za-z0-9_-]{43,128}$")
_PKCE_VERIFIER_RE  = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")


def _allowed_redirect_uris() -> set[str]:
    return {u.strip() for u in settings.MCP_ALLOWED_REDIRECT_URIS.split(",") if u.strip()}


def _is_allowed_redirect_uri(uri: str) -> bool:
    return any(hmac.compare_digest(uri, allowed) for allowed in _allowed_redirect_uris())


def _pkce_s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _redirect_error(redirect_uri: str, state: str, error: str, description: str = "") -> RedirectResponse:
    """Send an OAuth error back to the (already validated) client redirect_uri."""
    params = {"error": error, "state": state}
    if description:
        params["error_description"] = description
    return RedirectResponse(f"{redirect_uri}?{urllib.parse.urlencode(params)}")


def _mint_mcp_access_token(profile: dict) -> str:
    """Mint NexesisAI's own short-lived access JWT for an MCP client.

    Claims mirror the REST gateway's access token (sub/role/tenant_id/auth_version/kind)
    plus ``aud`` bound to this MCP server. Because the REST gateway verifies with no
    audience, PyJWT rejects any token that carries ``aud`` - so an MCP token can NOT be
    replayed against the REST API.
    """
    from jose import jwt as jose_jwt

    now = int(time.time())
    claims = {
        "sub": str(profile["user_id"]),
        "kind": "access",
        "role": str(profile.get("role") or "MEMBER").upper(),
        "tenant_id": str(profile.get("tenant_id") or settings.DEFAULT_TENANT_ID),
        "auth_version": int(profile.get("auth_version") or 0),
        "iat": now,
        "exp": now + int(settings.MCP_ACCESS_TOKEN_TTL_SECONDS),
        "aud": settings.MCP_SERVER_URL,
        "scope": "integrations:read integrations:write",
    }
    return jose_jwt.encode(claims, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


async def _google_verified_email(google_access_token: str) -> str | None:
    """Return the Google account email only if Google says it is verified."""
    try:
        async with pooled_request_client(GMAIL_CLIENT, timeout=15.0) as c:
            r = await c.get(
                _GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {google_access_token}"},
            )
        if r.status_code != 200:
            return None
        info = r.json()
    except Exception as exc:
        logger.warning("oauth userinfo lookup failed error_type=%s", type(exc).__name__)
        return None
    email = str(info.get("email") or "").strip().lower()
    verified = info.get("email_verified")
    if not email or verified not in (True, "true"):
        return None
    return email


async def _lookup_user_by_email(email: str) -> dict | None:
    """Find the existing, active NexesisAI user for this email (no auto-provisioning)."""
    try:
        from sharedlib.communication.call_service import acall_service
        resp = await acall_service(
            request_data={"method": "by_email", "request": {"email": email}},
            destination="wl_user_exchange",
            source="wl_integrations_exchange",
        )
    except Exception as exc:
        logger.warning("oauth user lookup failed error_type=%s", type(exc).__name__)
        return None
    if resp.get("code") != 200 or not isinstance(resp.get("response"), dict):
        return None
    profile = resp["response"]
    if not profile.get("user_id") or not profile.get("is_active", False):
        return None
    return profile


def _bad_request(error: str, description: str) -> JSONResponse:
    # Errors for an unverified redirect_uri are shown here, never redirected.
    return JSONResponse(
        {"error": error, "error_description": description},
        status_code=400,
        headers={"Cache-Control": "no-store"},
    )


# ── RFC 8414 Authorization Server Metadata ────────────────────────────────────

@router.get("/.well-known/oauth-authorization-server")
async def oauth_authorization_server_metadata():
    """
    RFC 8414 Authorization Server Metadata.
    Claude fetches this after discovering MCP_SERVER_URL from the protected resource doc.
    """
    base = settings.MCP_SERVER_URL
    return JSONResponse({
        "issuer":                 base,
        "authorization_endpoint": f"{base}/oauth/authorize",
        "token_endpoint":         f"{base}/oauth/token",
        "response_types_supported": ["code"],
        "grant_types_supported":    ["authorization_code"],
        "code_challenge_methods_supported": ["S256"],
        "scopes_supported": ["integrations:read", "integrations:write"],
        "token_endpoint_auth_methods_supported": ["none"],
    })


# ── /oauth/authorize — Claude redirects user here ────────────────────────────

@router.get("/oauth/authorize")
async def oauth_authorize(
    redirect_uri:          str = Query(...),
    state:                 str = Query(...),
    code_challenge:        str = Query(...),
    code_challenge_method: str = Query(default="S256"),
    response_type:         str = Query(default="code"),
    scope:                 str = Query(default=""),
    client_id:             str = Query(default=""),
):
    """
    Claude sends the user here. We:
    1. Store Claude's redirect_uri, state, code_challenge
    2. Generate our own PKCE pair for Google
    3. Redirect browser → Google OAuth
    """
    if not settings.GMAIL_CLIENT_ID:
        return JSONResponse({"error": "GMAIL_CLIENT_ID not configured"}, status_code=500)

    # Validate BEFORE doing anything else, and never redirect on failure.
    if not _is_allowed_redirect_uri(redirect_uri):
        logger.warning("oauth_authorize: rejected unregistered redirect_uri")
        return _bad_request("invalid_request", "redirect_uri is not registered")
    if response_type != "code":
        return _bad_request("unsupported_response_type", "only response_type=code is supported")
    if code_challenge_method != "S256":
        return _bad_request("invalid_request", "code_challenge_method must be S256")
    if not _PKCE_CHALLENGE_RE.fullmatch(code_challenge):
        return _bad_request("invalid_request", "invalid code_challenge")

    # Our internal state to correlate Google's callback back to Claude's request
    internal_state = secrets.token_urlsafe(24)

    # Our own PKCE verifier for Google (Google requires PKCE too)
    our_verifier  = base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode()
    our_challenge = base64.urlsafe_b64encode(
        hashlib.sha256(our_verifier.encode()).digest()
    ).rstrip(b"=").decode()

    await oauth_state_set(internal_state, {
        "claude_redirect_uri":   redirect_uri,
        "claude_state":          state,
        "claude_code_challenge": code_challenge,
        "our_verifier":          our_verifier,
    })

    params = {
        "client_id":             settings.GMAIL_CLIENT_ID,
        "redirect_uri":          _google_callback_url(),
        "response_type":         "code",
        "scope":                 _GMAIL_SCOPES,
        "access_type":           "offline",
        "prompt":                "consent",
        "state":                 internal_state,
        "code_challenge":        our_challenge,
        "code_challenge_method": "S256",
    }
    google_url = f"{_GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"
    logger.info("oauth_authorize → Google, internal_state=%s", internal_state)
    return RedirectResponse(google_url)


# ── /oauth/google/callback — Google redirects back here ──────────────────────

@router.get("/oauth/google/callback")
async def oauth_google_callback(
    code:  str = Query(default=""),
    state: str = Query(default=""),
    error: str = Query(default=""),
):
    """
    Google redirects here after user consents.
    We exchange the code for tokens, then redirect back to Claude.
    """
    pending = await oauth_state_pop(state)
    if not pending:
        logger.warning("oauth_google_callback: unknown state=%s", state)
        return JSONResponse({"error": "invalid_state"}, status_code=400)

    claude_redirect_uri   = pending["claude_redirect_uri"]
    claude_state          = pending["claude_state"]
    claude_code_challenge = pending["claude_code_challenge"]
    our_verifier          = pending["our_verifier"]

    # Defense in depth: re-check even though authorize already validated it.
    if not _is_allowed_redirect_uri(claude_redirect_uri):
        return _bad_request("invalid_request", "redirect_uri is not registered")

    if error:
        return _redirect_error(claude_redirect_uri, claude_state, "access_denied")

    # Exchange code with Google
    payload: dict = {
        "code":          code,
        "client_id":     settings.GMAIL_CLIENT_ID,
        "redirect_uri":  _google_callback_url(),
        "grant_type":    "authorization_code",
        "code_verifier": our_verifier,
    }
    if settings.GMAIL_CLIENT_SECRET:
        payload["client_secret"] = settings.GMAIL_CLIENT_SECRET

    async with pooled_request_client(GMAIL_CLIENT, timeout=15.0) as c:
        r = await c.post(_GOOGLE_TOKEN_URL, data=payload)

    if r.status_code != 200:
        logger.warning("Google token exchange failed status=%s", r.status_code)
        return _redirect_error(claude_redirect_uri, claude_state, "server_error", "token_exchange_failed")

    tokens        = r.json()
    google_access = tokens.get("access_token", "")
    google_refresh = tokens.get("refresh_token", "")
    if not google_access:
        return _redirect_error(claude_redirect_uri, claude_state, "server_error", "token_exchange_failed")

    # Identify the person: Google must vouch for the email, and a NexesisAI account
    # with that email must already exist and be active. We never create accounts here.
    email = await _google_verified_email(google_access)
    if not email:
        return _redirect_error(claude_redirect_uri, claude_state, "access_denied", "google_email_not_verified")
    profile = await _lookup_user_by_email(email)
    if not profile:
        logger.warning("oauth_google_callback: no active NexesisAI account for authenticated Google user")
        return _redirect_error(claude_redirect_uri, claude_state, "access_denied", "no_matching_account")
    user_id = str(profile["user_id"])

    # Keep Google credentials server-side so Gmail tools work; they never reach the client.
    if not google_refresh:
        return _redirect_error(claude_redirect_uri, claude_state, "server_error", "no_refresh_token")
    try:
        from package.app.handlers.integration_handlers import _store_token_server_side
        from package.app.managers.connections import set_user_connection
        await _store_token_server_side(
            user_id, google_access, google_refresh,
            int(tokens.get("expires_in", 0) or 0), tokens.get("scope", ""),
        )
        await set_user_connection(user_id, "email", is_active=True)
    except Exception as exc:
        logger.error("oauth_google_callback: storing Google credentials failed error_type=%s", type(exc).__name__)
        return _redirect_error(claude_redirect_uri, claude_state, "server_error", "storage_failed")

    # The client receives OUR token for this user, not Google's.
    access_token = _mint_mcp_access_token(profile)

    # Issue an opaque code that Claude will exchange at /oauth/token
    opaque_code = secrets.token_urlsafe(32)
    # Bind the code to the PKCE challenge and redirect_uri it was issued for.
    await oauth_code_set(opaque_code, json.dumps({
        "access_token":   access_token,
        "code_challenge": claude_code_challenge,
        "redirect_uri":   claude_redirect_uri,
    }))

    logger.info("oauth_google_callback: issued opaque_code user=%s", user_id)

    qs = urllib.parse.urlencode({"code": opaque_code, "state": claude_state})
    return RedirectResponse(f"{claude_redirect_uri}?{qs}")


# ── /oauth/token — Claude exchanges opaque code for access_token ──────────────

@router.post("/oauth/token")
async def oauth_token(request: Request):
    """
    Claude POSTs here with the opaque code and PKCE verifier.
    We return NexesisAI's own short-lived JWT as the Bearer token (never Google's).
    Claude sends it as Authorization: Bearer <token> on every MCP call.
    """
    # Accept both form-encoded and JSON bodies
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
    else:
        form = await request.form()
        body = dict(form)

    grant_type    = str(body.get("grant_type", ""))
    code          = str(body.get("code", ""))
    code_verifier = str(body.get("code_verifier", ""))
    redirect_uri  = str(body.get("redirect_uri", ""))

    no_store = {"Cache-Control": "no-store", "Pragma": "no-cache"}

    if grant_type != "authorization_code":
        return JSONResponse({"error": "unsupported_grant_type"}, status_code=400, headers=no_store)

    # Codes are single use: popping first means a failed attempt also burns the code.
    raw = await oauth_code_pop(code) if code else None
    if not raw:
        logger.warning("oauth_token: unknown or already-used code")
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=no_store)

    try:
        record = json.loads(raw)
        access_token   = record["access_token"]
        code_challenge = record["code_challenge"]
        bound_redirect = record["redirect_uri"]
    except (ValueError, KeyError, TypeError):
        logger.warning("oauth_token: malformed code record")
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=no_store)

    # PKCE (RFC 7636): verifier is mandatory and must hash to the stored challenge.
    if not _PKCE_VERIFIER_RE.fullmatch(code_verifier) or not hmac.compare_digest(
        _pkce_s256(code_verifier), code_challenge
    ):
        logger.warning("oauth_token: PKCE verification failed")
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=no_store)

    # RFC 6749 4.1.3: if the client sends redirect_uri it must match the one used at authorize.
    if redirect_uri and not hmac.compare_digest(redirect_uri, bound_redirect):
        logger.warning("oauth_token: redirect_uri mismatch")
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=no_store)

    logger.info("oauth_token: issued access_token to client")
    return JSONResponse(
        {
            "access_token": access_token,
            "token_type":   "Bearer",
            "expires_in":   int(settings.MCP_ACCESS_TOKEN_TTL_SECONDS),
            "scope":        "integrations:read integrations:write",
        },
        headers=no_store,
    )
