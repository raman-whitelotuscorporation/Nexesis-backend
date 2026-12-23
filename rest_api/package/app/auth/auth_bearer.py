"""
auth_bearer.py — JWT auth dependency for FastAPI routes.
Mirrors reference JWTBearer(HTTPBearer):
  - Validates Bearer token
  - Attaches decoded payload to request.state.credentials
  - Raises CustomHTTPException (401/403) — not plain HTTPException
  - Checks AUTH_ROUTES permission table
"""
import logging

from fastapi import Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from package.app.auth.auth_handler import AuthHandler
from package.app.auth.auth_routes import AUTH_ROUTES
from sharedlib.api.exception import CustomHTTPException
from sharedlib.db.tenant import set_tenant

logger = logging.getLogger(__name__)

_http_bearer = HTTPBearer(auto_error=False)


class JWTBearer(HTTPBearer):
    """
    Mirrors reference JWTBearer(HTTPBearer):
      - __call__ validates token, checks permissions, attaches payload
      - request.credentials = payload (same as reference request.credentials)
    Falls back to wl_access HttpOnly cookie when no Authorization header is present.
    """
    def __init__(self, auto_error: bool = True):
        super().__init__(auto_error=auto_error)

    async def __call__(self, request: Request):
        # Try Authorization header first
        credentials: HTTPAuthorizationCredentials | None = None
        try:
            credentials = await super().__call__(request)
        except Exception:
            pass  # will fall through to cookie fallback

        token: str | None = None
        if credentials and credentials.scheme.lower() == "bearer":
            token = credentials.credentials
        else:
            # Fall back to HttpOnly cookie
            token = request.cookies.get("wl_access")

        if not token:
            raise CustomHTTPException(status_code=401, message="Missing or invalid Authorization header")

        payload = AuthHandler.decode_access(token)
        if not payload:
            raise CustomHTTPException(status_code=401, message="Invalid or expired token")

        try:
            payload = await AuthHandler.validate_current_user(payload)
        except Exception:
            logger.exception("Current-user authorization lookup failed")
            raise CustomHTTPException(
                status_code=503,
                message="Authorization service is temporarily unavailable",
            )
        if not payload:
            raise CustomHTTPException(
                status_code=401,
                message="Your session is no longer valid. Please sign in again.",
            )

        # ── Permission check (mirrors reference AUTH_ROUTES lookup) ───────────
        route = request.scope.get("route")
        if route:
            tag = route.tags[0] if route.tags else ""
            route_name = route.name or ""
            route_config = AUTH_ROUTES.get(tag, {}).get(route_name)
            if route_config:
                required = route_config.get("permissions", "all")
                if required != "all":
                    user_role = payload.get("role", "MEMBER")
                    if user_role not in required:
                        raise CustomHTTPException(
                            status_code=403,
                            message=f"Insufficient permissions for {tag}.{route_name}",
                        )

        # ── Attach to request (mirrors reference request.credentials) ─────────
        request.credentials = payload
        request.state.credentials = payload
        set_tenant(payload.get("tenant_id"))  # per-request context for RLS
        return token  # return the raw token string (cookie or bearer)
