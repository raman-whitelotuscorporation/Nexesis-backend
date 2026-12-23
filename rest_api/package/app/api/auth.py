"""
api/auth.py — Auth endpoints.
Mirrors Devops_testing bill.py pattern exactly:
  - response: Response param on every handler
  - -> ReturnSchema | BaseResponseSchema typed return annotations
  - acall_service(..., destination=..., source=...) explicit named args
  - response.status_code = data["code"] on every call
  - Gateway issues JWT — user-svc returns profile dict only
  - Tokens are set as HttpOnly cookies AND returned in body for backward compat
"""
from __future__ import annotations
import logging

from fastapi import APIRouter, Request, Response

from package.app.api.call_service import acall_service
from package.app.auth import protection
from package.app.auth.auth_handler import AuthHandler
from package.app.cache.refresh_token import RefreshTokenCache
from package.app.schemas import (
    RegisterRequestSchema,
    LoginRequestSchema,
    RefreshRequestSchema,
    BaseResponseSchema,
    LoginResponseSchema,
    TokenResponseSchema,
    UserResponseSchema,
    RegisterResponseSchema,
)
from package.app.settings import settings

logger = logging.getLogger(__name__)

auth_router = APIRouter(prefix="/auth", tags=["auth"])

_SECURE_COOKIE = not settings.DEVELOP


def _set_auth_cookies(response: Response, tokens: dict) -> None:
    """Write access + refresh tokens as HttpOnly cookies.
    Also sets a plain wl_auth=1 cookie (readable by JS) so the frontend
    can detect an active session without reading the token value.
    """
    response.set_cookie(
        key="wl_access",
        value=tokens["access_token"],
        httponly=True,
        secure=_SECURE_COOKIE,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )
    response.set_cookie(
        key="wl_refresh",
        value=tokens["refresh_token"],
        httponly=True,
        secure=_SECURE_COOKIE,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        path="/api/auth/refresh",
    )
    # Plain JS-readable sentinel — lets the frontend know a session exists
    # without exposing the token value.
    response.set_cookie(
        key="wl_auth",
        value="1",
        httponly=False,
        secure=_SECURE_COOKIE,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )


def _clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(key="wl_access", path="/", samesite="lax")
    response.delete_cookie(key="wl_refresh", path="/api/auth/refresh", samesite="lax")
    response.delete_cookie(key="wl_auth", path="/", samesite="lax")


# ── OAuth short-code exchange ────────────────────────────────────────────────

@auth_router.get("/oauth-code")
async def get_oauth_code(
    request: Request,
    response: Response,
) -> BaseResponseSchema:
    """
    GET /api/auth/oauth-code
    Issues a one-time 6-digit short code bound to the authenticated user.
    The frontend passes ?code=<short_code> to the OAuth start URL instead of
    putting the JWT access token in the URL query string.
    Requires a valid access token (HttpOnly cookie or Authorization header).
    """
    from package.app.cache.short_code import ShortCode

    token: str | None = request.cookies.get("wl_access")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
    if not token:
        response.status_code = 401
        return {"message": "Authentication required."}

    payload = AuthHandler.decode_access(token)
    if not payload:
        response.status_code = 401
        return {"message": "Invalid or expired token."}
    try:
        payload = await AuthHandler.validate_current_user(payload)
    except Exception:
        logger.exception("OAuth short-code identity validation failed")
        response.status_code = 503
        return {"message": "Authentication service is temporarily unavailable."}
    if not payload:
        response.status_code = 401
        return {"message": "Invalid or expired token."}

    sc = ShortCode(key="wl_oauth_code", cache_timeout=300)  # 5-minute TTL
    code = await sc.create(
        payload["sub"],
        extra_data={
            "tenant_id": payload.get("tenant_id", "default"),
            "role": payload.get("role", "MEMBER"),
            "auth_version": int(payload.get("auth_version", 0) or 0),
        },
    )
    return {"message": code}


# ── Register ──────────────────────────────────────────────────────────────────

@auth_router.post("/register", status_code=201)
async def register(
    req: RegisterRequestSchema,
    request: Request,
    response: Response,
) -> RegisterResponseSchema | BaseResponseSchema:
    """
    POST /api/auth/register
      → acall_service(method="user_create")
          destination=EXCHANGE_USER, source=EXCHANGE_REST_API
          → user-svc POST /api/user-svc/register
              → register() in user/handlers/user_handlers.py
                  → DB: INSERT user → return _profile(user) dict
      → gateway: AuthHandler.make_tokens() — JWT issued HERE only
      → return {access_token, refresh_token, user}
    """
    blocked = await protection.check_ip_limit(
        request, "register", settings.REGISTER_IP_LIMIT, 3600
    ) or await protection.check_captcha(request, req.captcha_token)
    if blocked:
        return blocked

    data = await acall_service(
        request_data={
            "method": "user_create",
            "request": req.model_dump(exclude={"captcha_token"}),
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] not in (200, 201):
        msg = data["response"].get("message", "") if isinstance(data["response"], dict) else str(data["response"])
        # Preserve a useful validation message for workspace invitation failures.
        if data["code"] in (400, 409):
            return {"message": msg or "Registration could not be completed."}
        return {"message": "Registration failed."}

    user = data["response"]
    try:
        tokens = await AuthHandler.make_tokens(
            user["user_id"], user.get("role", "MEMBER"),
            user.get("tenant_id", "default"), user.get("timezone", "UTC"),
            user.get("timezone_source", "unknown"),
            bool(user.get("timezone_confirmed", False)),
            int(user.get("auth_version", 0) or 0),
        )
    except RuntimeError as exc:
        response.status_code = 503
        return {"message": str(exc)}

    logger.info("User registered: %s", req.email.replace("\n", "").replace("\r", ""))
    _set_auth_cookies(response, tokens)
    return {**tokens, "user": user}


# ── Login ─────────────────────────────────────────────────────────────────────

@auth_router.post("/login")
async def login(
    req: LoginRequestSchema,
    request: Request,
    response: Response,
) -> LoginResponseSchema | BaseResponseSchema:
    """
    POST /api/auth/login
      → acall_service(method="login")
          destination=EXCHANGE_USER, source=EXCHANGE_REST_API
          → user-svc POST /api/user-svc/login
              → login() in user/handlers/user_handlers.py
                  → DB: verify email+password → return _profile(user) dict
      → gateway: AuthHandler.make_tokens() — JWT issued HERE only
      → return {access_token, refresh_token, user}
    """
    blocked = (
        await protection.check_ip_limit(request, "login", settings.LOGIN_IP_LIMIT, 300)
        or await protection.reserve_login_attempt(request, req.email)
    )
    if blocked:
        return blocked

    data = await acall_service(
        request_data={
            "method": "login",
            "request": {"email": req.email, "password": req.password},
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 200 or data["code"] >= 500:
        await protection.release_login_attempt(request, req.email, data["code"] == 200)
    if data["code"] != 200:
        return {"message": "Invalid email or password."}

    user = data["response"]
    try:
        tokens = await AuthHandler.make_tokens(
            user["user_id"], user.get("role", "MEMBER"),
            user.get("tenant_id", "default"), user.get("timezone", "UTC"),
            user.get("timezone_source", "unknown"),
            bool(user.get("timezone_confirmed", False)),
            int(user.get("auth_version", 0) or 0),
        )
    except RuntimeError as exc:
        response.status_code = 503
        return {"message": str(exc)}

    logger.info("User login: %s", req.email.replace("\n", "").replace("\r", ""))
    _set_auth_cookies(response, tokens)
    return LoginResponseSchema(
        access_token=tokens["access_token"],
        refresh_token=tokens["refresh_token"],
        user=user,
    )


# ── Refresh ───────────────────────────────────────────────────────────────────

@auth_router.post("/refresh")
async def refresh_token(
    request: Request,
    response: Response,
    req: RefreshRequestSchema | None = None,
) -> TokenResponseSchema | BaseResponseSchema:
    """
    POST /api/auth/refresh
    Accepts refresh token from JSON body (legacy) or wl_refresh HttpOnly cookie.
    """
    blocked = await protection.check_ip_limit(request, "refresh", settings.REFRESH_IP_LIMIT, 60)
    if blocked:
        return blocked

    # Resolve refresh token: body takes precedence, cookie is fallback
    rt: str | None = None
    if req and req.refresh_token:
        rt = req.refresh_token
    else:
        rt = request.cookies.get("wl_refresh")
    if not rt:
        response.status_code = 401
        return {"message": "Invalid or expired refresh token."}

    payload = AuthHandler.decode_refresh(rt)
    if not payload:
        response.status_code = 401
        return {"message": "Invalid or expired refresh token."}

    user_id = payload["sub"]
    cache = RefreshTokenCache()

    # Step 1: validate old token exists (non-destructive — keeps it valid if we fail later).
    cached = await cache.validate(user_id, rt)
    if not cached:
        response.status_code = 401
        return {"message": "Invalid or expired refresh token."}

    data = await acall_service(
        request_data={
            "method": "get_single",
            "request": {"user_id": user_id},
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] != 200:
        return {"message": "User not found."}

    user = data["response"]
    try:
        refresh_version = int(payload.get("auth_version", 0) or 0)
        current_version = int(user.get("auth_version", 0) or 0)
    except (TypeError, ValueError):
        refresh_version = -1
        current_version = 0
    if refresh_version != current_version:
        # Password resets/changes and role changes invalidate every refresh token
        # issued against the previous authorization version.
        await cache.delete_token(user_id, rt)
        response.status_code = 401
        _clear_auth_cookies(response)
        return {"message": "Session has expired. Please sign in again."}

    # Step 2: create and store the new tokens FIRST.
    # If Redis fails here, RuntimeError is raised and the old token is still valid.
    try:
        new_tokens = await AuthHandler.make_tokens(
            user_id, user.get("role", "MEMBER"),
            user.get("tenant_id", "default"), user.get("timezone", "UTC"),
            user.get("timezone_source", "unknown"),
            bool(user.get("timezone_confirmed", False)),
            int(user.get("auth_version", 0) or 0),
        )
    except RuntimeError as exc:
        response.status_code = 503
        return {"message": str(exc)}

    # Step 3: atomically consume the old token only after the new one is safely stored.
    # Two concurrent refreshes with the same old token: only the first consume() wins;
    # the second gets None and returns 401 — the new token from the first is already live.
    consumed = await cache.consume(user_id, rt)
    if not consumed:
        # Race: another request already consumed this token and issued a new one.
        # Roll back the token we just stored to avoid a dangling extra token.
        await cache.delete_if_exists(user_id, new_tokens["refresh_token"])
        response.status_code = 401
        return {"message": "Invalid or expired refresh token."}

    _set_auth_cookies(response, new_tokens)
    return new_tokens


# ── Logout ────────────────────────────────────────────────────────────────────

@auth_router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    req: RefreshRequestSchema | None = None,
) -> BaseResponseSchema:
    """
    POST /api/auth/logout
    Accepts refresh token from JSON body (legacy) or wl_refresh HttpOnly cookie.
    """
    rt: str | None = None
    if req and req.refresh_token:
        rt = req.refresh_token
    else:
        rt = request.cookies.get("wl_refresh")
    if rt:
        payload = AuthHandler.decode_refresh(rt)
        if payload and payload.get("sub"):
            await AuthHandler.delete_refresh_token(payload["sub"], rt)
    _clear_auth_cookies(response)
    response.status_code = 200
    return {"message": "Logged out successfully."}


