"""An access token minted for the MCP server must be useless against the REST gateway.

The integrations service puts an ``aud`` (the MCP server URL) in the JWTs it issues to MCP clients.
The gateway verifies with no audience, and PyJWT rejects any token that carries ``aud`` in that case.
This test pins that property against the gateway's REAL AuthHandler.
"""
import time

import jwt

from package.app.auth.auth_handler import AuthHandler
from package.app.settings import settings


def _token(**extra):
    now = int(time.time())
    claims = {"sub": "u1", "kind": "access", "role": "MEMBER", "tenant_id": "t", "auth_version": 0,
              "iat": now, "exp": now + 600, **extra}
    return jwt.encode(claims, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def test_gateway_accepts_a_normal_access_token():
    assert AuthHandler.decode_access(_token()) is not None


def test_gateway_rejects_a_token_issued_for_the_mcp_audience():
    assert AuthHandler.decode_access(_token(aud="https://mcp.example.test")) is None
