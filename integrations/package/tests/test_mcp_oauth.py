"""Security tests for the MCP OAuth endpoints (redirect_uri allowlist + PKCE)."""
from __future__ import annotations

import base64
import hashlib
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
from jose import jwt as jose_jwt

from package.app.mcp import oauth, server
from package.app.settings import settings as app_settings

GOOD_REDIRECT = "https://claude.ai/api/mcp/auth_callback"
EVIL_REDIRECT = "https://evil.example/steal"
VERIFIER = "a" * 43 + "-._~" + "b" * 10
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).rstrip(b"=").decode()


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(oauth.settings, "GMAIL_CLIENT_ID", "test-client", raising=False)
    monkeypatch.setattr(oauth.settings, "MCP_SERVER_URL", "https://mcp.test", raising=False)
    monkeypatch.setattr(oauth.settings, "GMAIL_MCP_REDIRECT_URI", "", raising=False)
    monkeypatch.setattr(oauth.settings, "MCP_ALLOWED_REDIRECT_URIS", GOOD_REDIRECT)


@pytest.fixture
def store(monkeypatch):
    """In-memory replacement for the Redis-backed state/code stores."""
    states, codes = {}, {}

    async def state_set(k, v, ttl=600): states[k] = v
    async def state_pop(k): return states.pop(k, None)
    async def code_set(k, v, ttl=300): codes[k] = v
    async def code_pop(k): return codes.pop(k, None)

    monkeypatch.setattr(oauth, "oauth_state_set", state_set)
    monkeypatch.setattr(oauth, "oauth_state_pop", state_pop)
    monkeypatch.setattr(oauth, "oauth_code_set", code_set)
    monkeypatch.setattr(oauth, "oauth_code_pop", code_pop)
    return states, codes


def _params(**over):
    p = {"redirect_uri": GOOD_REDIRECT, "state": "s1", "code_challenge": CHALLENGE,
         "code_challenge_method": "S256", "response_type": "code"}
    p.update(over)
    return p


# ── /oauth/authorize ──────────────────────────────────────────────────────────

@pytest.mark.anyio
async def test_authorize_rejects_unregistered_redirect_uri(client, store):
    r = await client.get("/oauth/authorize", params=_params(redirect_uri=EVIL_REDIRECT),
                         follow_redirects=False)
    assert r.status_code == 400          # shown as an error, NOT a redirect
    assert "location" not in r.headers
    assert not store[0]                  # nothing was stored


@pytest.mark.anyio
@pytest.mark.parametrize("uri", [
    GOOD_REDIRECT + "/",                         # trailing slash
    GOOD_REDIRECT + "?x=1",                      # extra query
    "https://claude.ai.evil.example/api/mcp/auth_callback",
    "http://claude.ai/api/mcp/auth_callback",    # wrong scheme
])
async def test_authorize_requires_exact_match(client, store, uri):
    r = await client.get("/oauth/authorize", params=_params(redirect_uri=uri), follow_redirects=False)
    assert r.status_code == 400


@pytest.mark.anyio
async def test_authorize_rejects_plain_pkce_and_bad_challenge(client, store):
    r = await client.get("/oauth/authorize", params=_params(code_challenge_method="plain"))
    assert r.status_code == 400
    r = await client.get("/oauth/authorize", params=_params(code_challenge="short"))
    assert r.status_code == 400


@pytest.mark.anyio
async def test_authorize_accepts_registered_redirect(client, store):
    r = await client.get("/oauth/authorize", params=_params(), follow_redirects=False)
    assert r.status_code in (302, 307)
    assert urlparse(r.headers["location"]).netloc == "accounts.google.com"


# ── /oauth/google/callback → /oauth/token ─────────────────────────────────────

ALICE = {"user_id": "u-alice", "email": "alice@corp.test", "role": "MEMBER",
         "tenant_id": "acme", "auth_version": 3, "is_active": True}


class _Resp:
    def __init__(self, status, payload): self.status_code, self._p = status, payload
    def json(self): return self._p


def _google(*, email="alice@corp.test", verified=True, refresh="g-refresh", token_status=200):
    """Fake Google: token endpoint (POST) + userinfo (GET)."""
    class C:
        async def post(self, url, data=None, **kw):
            body = {"access_token": "GOOGLE-SECRET-ACCESS", "expires_in": 3599, "scope": "gmail"}
            if refresh: body["refresh_token"] = refresh
            return _Resp(token_status, body)
        async def get(self, url, headers=None, **kw):
            return _Resp(200, {"email": email, "email_verified": verified})
    @asynccontextmanager
    async def pooled(*a, **k): yield C()
    return pooled


@pytest.fixture
def backend(monkeypatch):
    """Fake user service + credential storage; records what was stored."""
    calls = {"stored": [], "connected": [], "lookup": []}
    users = {"alice@corp.test": dict(ALICE)}

    async def acall_service(request_data, **kw):
        calls["lookup"].append(request_data)
        u = users.get(request_data["request"]["email"])
        return {"code": 200, "response": u} if u else {"code": 404, "response": "User not found"}

    async def store(user_id, access, refresh, expires_in, scopes):
        calls["stored"].append((user_id, access, refresh))
    async def connect(user_id, plugin, is_active=True, **kw):
        calls["connected"].append((user_id, plugin, is_active))

    import importlib
    # sharedlib.communication re-exports a *function* named call_service, so resolve the module explicitly.
    monkeypatch.setattr(importlib.import_module("sharedlib.communication.call_service"), "acall_service", acall_service)
    monkeypatch.setattr("package.app.handlers.integration_handlers._store_token_server_side", store)
    monkeypatch.setattr("package.app.managers.connections.set_user_connection", connect)
    monkeypatch.setattr(oauth.settings, "JWT_SECRET_KEY", "unit-test-secret", raising=False)
    calls["users"] = users
    return calls


async def _login(client, store, *, google=None):
    """authorize + Google callback. Returns the callback's redirect query params."""
    await client.get("/oauth/authorize", params=_params(), follow_redirects=False)
    internal_state = next(iter(store[0]))
    with patch.object(oauth, "pooled_request_client", google or _google()):
        r = await client.get("/oauth/google/callback",
                             params={"code": "g", "state": internal_state}, follow_redirects=False)
    assert r.status_code in (302, 307)
    loc = urlparse(r.headers["location"])
    assert f"{loc.scheme}://{loc.netloc}{loc.path}" == GOOD_REDIRECT
    return parse_qs(loc.query)


def _token_body(code, **over):
    b = {"grant_type": "authorization_code", "code": code, "code_verifier": VERIFIER,
         "redirect_uri": GOOD_REDIRECT}
    b.update(over)
    return b


@pytest.mark.anyio
async def test_full_flow_returns_our_jwt_not_googles_token(client, store, backend):
    q = await _login(client, store)
    r = await client.post("/oauth/token", data=_token_body(q["code"][0]))
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    token = r.json()["access_token"]
    assert "GOOGLE-SECRET-ACCESS" not in r.text and token != "GOOGLE-SECRET-ACCESS"

    claims = jose_jwt.decode(token, "unit-test-secret", algorithms=["HS256"], audience="https://mcp.test")
    assert claims["sub"] == "u-alice" and claims["kind"] == "access"
    assert claims["tenant_id"] == "acme" and claims["auth_version"] == 3 and claims["role"] == "MEMBER"
    assert claims["exp"] - claims["iat"] == app_settings.MCP_ACCESS_TOKEN_TTL_SECONDS

    # Google credentials were stored server-side for that user and the connection activated
    assert backend["stored"] == [("u-alice", "GOOGLE-SECRET-ACCESS", "g-refresh")]
    assert backend["connected"] == [("u-alice", "email", True)]


@pytest.mark.anyio
async def test_unknown_account_is_denied_and_nothing_is_issued_or_stored(client, store, backend):
    backend["users"].clear()
    q = await _login(client, store)
    assert q["error"] == ["access_denied"] and "code" not in q
    assert not store[1] and not backend["stored"]          # no code, no credentials stored


@pytest.mark.anyio
async def test_inactive_account_is_denied(client, store, backend):
    backend["users"]["alice@corp.test"]["is_active"] = False
    q = await _login(client, store)
    assert q["error"] == ["access_denied"] and "code" not in q


@pytest.mark.anyio
async def test_unverified_google_email_is_denied(client, store, backend):
    q = await _login(client, store, google=_google(verified=False))
    assert q["error"] == ["access_denied"] and not backend["lookup"]   # never even looked up


@pytest.mark.anyio
async def test_email_match_is_case_insensitive_via_google_email(client, store, backend):
    q = await _login(client, store, google=_google(email="Alice@Corp.Test"))
    assert "code" in q and backend["lookup"][0]["request"]["email"] == "alice@corp.test"


@pytest.mark.anyio
async def test_missing_refresh_token_is_an_error(client, store, backend):
    q = await _login(client, store, google=_google(refresh=""))
    assert q["error"] == ["server_error"] and "code" not in q


@pytest.mark.anyio
async def test_storage_failure_is_an_error_not_a_half_login(client, store, backend, monkeypatch):
    async def boom(*a, **k): raise RuntimeError("db down")
    monkeypatch.setattr("package.app.handlers.integration_handlers._store_token_server_side", boom)
    q = await _login(client, store)
    assert q["error"] == ["server_error"] and "code" not in q


@pytest.mark.anyio
async def test_token_requires_code_verifier(client, store, backend):
    code = (await _login(client, store))["code"][0]
    body = _token_body(code); body.pop("code_verifier")
    r = await client.post("/oauth/token", data=body)
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant"


@pytest.mark.anyio
async def test_token_rejects_wrong_verifier(client, store, backend):
    code = (await _login(client, store))["code"][0]
    r = await client.post("/oauth/token", data=_token_body(code, code_verifier="z" * 50))
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant"


@pytest.mark.anyio
async def test_failed_attempt_burns_the_code(client, store, backend):
    code = (await _login(client, store))["code"][0]
    await client.post("/oauth/token", data=_token_body(code, code_verifier="z" * 50))
    assert (await client.post("/oauth/token", data=_token_body(code))).status_code == 400


@pytest.mark.anyio
async def test_code_is_single_use(client, store, backend):
    code = (await _login(client, store))["code"][0]
    assert (await client.post("/oauth/token", data=_token_body(code))).status_code == 200
    assert (await client.post("/oauth/token", data=_token_body(code))).status_code == 400


@pytest.mark.anyio
async def test_token_rejects_redirect_uri_mismatch(client, store, backend):
    code = (await _login(client, store))["code"][0]
    r = await client.post("/oauth/token", data=_token_body(code, redirect_uri=EVIL_REDIRECT))
    assert r.status_code == 400


# ── /mcp: who is allowed in ───────────────────────────────────────────────────

def _jwt(**over):
    now = int(time.time())
    claims = {"sub": "u-alice", "kind": "access", "role": "MEMBER", "tenant_id": "acme",
              "iat": now, "exp": now + 600}
    claims.update(over)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jose_jwt.encode(claims, "unit-test-secret", algorithm="HS256")


class _Req:
    def __init__(self, token=""): self.headers = {"Authorization": f"Bearer {token}"} if token else {}


@pytest.fixture
def mcp_cfg(monkeypatch):
    monkeypatch.setattr(server.settings, "JWT_SECRET_KEY", "unit-test-secret", raising=False)
    monkeypatch.setattr(server.settings, "MCP_SERVER_URL", "https://mcp.test", raising=False)


def test_identity_accepts_our_mcp_token(mcp_cfg):
    ident = server._extract_identity(_Req(_jwt(aud="https://mcp.test")))
    assert ident["user_id"] == "u-alice" and ident["tenant_id"] == "acme"


def test_identity_accepts_a_normal_gateway_access_token(mcp_cfg):
    assert server._extract_identity(_Req(_jwt()))["user_id"] == "u-alice"


def test_identity_rejects_refresh_tokens(mcp_cfg):
    assert server._extract_identity(_Req(_jwt(kind="refresh")))["user_id"] == ""


def test_identity_rejects_token_for_another_audience(mcp_cfg):
    assert server._extract_identity(_Req(_jwt(aud="https://other.example")))["user_id"] == ""


def test_identity_rejects_expired_token(mcp_cfg):
    assert server._extract_identity(_Req(_jwt(exp=int(time.time()) - 5)))["user_id"] == ""


# (REST-gateway replay protection is tested in rest_api/package/tests/test_mcp_token_isolation.py)


def _rpc(method, **params): return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


@pytest.mark.anyio
async def test_protected_tool_without_token_gets_401_with_discovery_header(client, mcp_cfg):
    r = await client.post("/mcp", json=_rpc("tools/call", name="gmail_search", arguments={}))
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == (
        'Bearer resource_metadata="https://mcp.test/.well-known/oauth-protected-resource"')


@pytest.mark.anyio
async def test_batch_with_one_protected_call_is_401(client, mcp_cfg):
    batch = [_rpc("ping"), _rpc("tools/call", name="gmail_search", arguments={})]
    assert (await client.post("/mcp", json=batch)).status_code == 401


@pytest.mark.anyio
async def test_public_endpoints_and_tools_still_work_without_login(client, mcp_cfg):
    assert (await client.post("/mcp", json=_rpc("initialize"))).status_code == 200
    r = await client.post("/mcp", json=_rpc("tools/list"))
    assert r.status_code == 200 and r.json()["result"]["tools"]
    r = await client.post("/mcp", json=_rpc("tools/call", name="calculate", arguments={"expression": "15 * 8 + 12"}))
    assert r.status_code == 200 and "132" in r.json()["result"]["content"][0]["text"]


@pytest.mark.anyio
async def test_protected_tool_with_valid_token_is_executed_as_that_user(client, mcp_cfg):
    seen = {}
    async def fake_execute(name, args, *, user_id, user_role, tenant_id):
        seen.update(name=name, user_id=user_id, tenant_id=tenant_id); return "ok"
    with patch.object(server, "execute_tool", fake_execute):
        r = await client.post("/mcp", json=_rpc("tools/call", name="gmail_search", arguments={}),
                              headers={"Authorization": f"Bearer {_jwt(aud='https://mcp.test')}"})
    assert r.status_code == 200 and r.json()["result"]["isError"] is False
    assert seen == {"name": "gmail_search", "user_id": "u-alice", "tenant_id": "acme"}


def test_default_settings_register_claude_callbacks_and_sane_ttl(monkeypatch):
    monkeypatch.undo()   # drop the autouse overrides: test the REAL defaults
    uris = oauth._allowed_redirect_uris()
    assert "https://claude.ai/api/mcp/auth_callback" in uris
    assert all(u.startswith("https://") for u in uris)
    assert 60 <= app_settings.MCP_ACCESS_TOKEN_TTL_SECONDS <= 86400
