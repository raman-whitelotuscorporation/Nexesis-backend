import time
import json
import httpx
import logging
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse, RedirectResponse

from package.app.api.call_service import acall_service
from package.app.auth.auth_handler import AuthHandler
from package.app.settings import settings
from sharedlib.timezones import resolve_timezone

proxy_router = APIRouter()
logger = logging.getLogger(__name__)

# ── HTTP client ───────────────────────────────────────────────────────────────

_http_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
    return _http_client


# ── Per-user rate limiter (Redis sliding window) ──────────────────────────────

_redis = None


def _get_redis():
    global _redis
    if _redis is None:
        import redis.asyncio as aioredis
        _redis = aioredis.from_url(settings.LIMITER_REDIS_URI, decode_responses=True)
    return _redis


async def close_proxy_clients() -> None:
    """Release module-level HTTP and Redis clients on gateway shutdown."""
    global _http_client, _redis
    client, _http_client = _http_client, None
    redis_client, _redis = _redis, None
    if client is not None:
        try:
            await client.aclose()
        except Exception as exc:
            logger.debug("Proxy HTTP client close failed: %s", exc)
    if redis_client is not None:
        try:
            await redis_client.aclose()
        except Exception as exc:
            logger.debug("Proxy Redis client close failed: %s", exc)


async def _check_rate_limit(user_id: str) -> tuple[bool, int]:
    if not settings.RATE_LIMITER_ENABLED or not user_id:
        return True, 0
    r = _get_redis()
    key = f"rl:chat:{user_id}"
    now = time.time()
    window = settings.CHAT_RATE_WINDOW
    limit = settings.CHAT_RATE_LIMIT
    try:
        pipe = r.pipeline()
        pipe.zremrangebyscore(key, 0, now - window)
        pipe.zcard(key)
        pipe.zadd(key, {str(now): now})
        pipe.expire(key, window)
        results = await pipe.execute()
        count = results[1]
        if count >= limit:
            oldest = await r.zrange(key, 0, 0, withscores=True)
            retry_after = int(window - (now - oldest[0][1])) + 1 if oldest else window
            await r.zrem(key, str(now))
            return False, retry_after
        return True, 0
    except Exception as e:
        logger.warning("Rate limiter Redis error: %s", e)
        return True, 0


# ── Route map: /api/<prefix> → upstream service ───────────────────────────────

_ROUTES = {
    "/chat":         settings.CHAT_SERVICE_URL,
    "/integrations": settings.INTEGRATIONS_SERVICE_URL,
}

_PUBLIC_PREFIXES = (
    "/user/register",
    "/user/login",
    "/user/refresh",
    "/user/logout",
    "/user/ping",
    "/health",
    "/integrations/gmail/auth",
    "/integrations/gmail/callback",
    "/integrations/jira/auth",
    "/integrations/jira/callback",
    "/integrations/slack/auth",
    "/integrations/slack/callback",
    "/integrations/google_cal/auth",
    "/integrations/google_cal/callback",
    "/integrations/google_drive/auth",
    "/integrations/google_drive/callback",
    "/integrations/teams/auth",
    "/integrations/teams/callback",
    # Provider-originated webhooks carry no user JWT; the integrations service
    # authenticates each one with its own signature / shared-secret check.
    "/integrations/webhooks/jira",
    "/integrations/webhooks/slack",
    "/integrations/webhooks/teams",
)
_STREAM_PATH = "/chat/stream"
_OAUTH_TOKEN_QUERY_PREFIX = "/integrations/"


def _is_public(full_path: str) -> bool:
    return any(full_path == p or full_path.startswith(p + "/") for p in _PUBLIC_PREFIXES)


def _is_blocked_path(full_path: str) -> bool:
    """Service-to-service routes (``/internal/...``) are never reachable via the gateway.

    The gateway injects ``x-internal-secret`` for authenticated users, so exposing an
    internal route would let any logged-in user call it with service credentials.
    Dot segments are rejected so the check cannot be sidestepped by path traversal.
    """
    segments = [seg.casefold() for seg in full_path.split("/") if seg]
    return any(seg in {"internal", ".", ".."} or seg.startswith("..") for seg in segments)


def _chat_payload_limit_error(full_path: str, method: str, body: bytes) -> JSONResponse | None:
    """Enforce the declared 4000-character chat fields on the proxied SSE route."""
    if full_path != "/chat/stream" or method.upper() != "POST":
        return None
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None  # Preserve the upstream parser's existing handling of invalid JSON.
    if not isinstance(payload, dict):
        return None
    for field in ("message", "display_message"):
        value = payload.get(field)
        if isinstance(value, str) and len(value) > 4000:
            return JSONResponse(
                status_code=422,
                content={"message": "String should have at most 4000 characters"},
            )
    return None


def _resolve(path: str) -> str | None:
    for prefix, upstream in _ROUTES.items():
        # Match whole path segments: "/users" must not be routed to "/user".
        if path == prefix or path.startswith(prefix + "/"):
            svc = prefix.strip("/")  # e.g. "integrations"
            tail = path[len(prefix):]  # e.g. "/gmail/auth"
            return f"{upstream}/api/{svc}-svc{tail}"
    return None


@proxy_router.api_route(
    "/{path:path}",
    methods=["GET", "POST", "DELETE", "PUT", "PATCH"],
    include_in_schema=False,
)
async def proxy(path: str, request: Request):
    full_path = f"/{path}"
    target_url = _resolve(full_path)
    if not target_url:
        return JSONResponse(status_code=404, content={"error": f"No route for {full_path}"})

    if _is_blocked_path(full_path):
        return JSONResponse(status_code=404, content={"error": f"No route for {full_path}"})

    is_public = _is_public(full_path)
    payload = None
    token_from_query = False
    if not is_public:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.removeprefix("Bearer ").strip()
        elif request.method == "GET" and full_path.startswith(_OAUTH_TOKEN_QUERY_PREFIX):
            # Browser redirect flows cannot set headers. Query-string JWTs are accepted
            # only for GET integration routes, never for the rest of the API.
            token = request.query_params.get("token", "")
            token_from_query = bool(token)
        else:
            token = ""
        # Fall back to HttpOnly cookie (set by login/register when no Bearer header)
        if not token:
            token = request.cookies.get("wl_access", "")
        if not token:
            return JSONResponse(status_code=401, content={"error": "Authorization required"})
        payload = AuthHandler.decode_access(token)
        if not payload:
            return JSONResponse(status_code=401, content={"error": "Token is invalid or expired"})
        try:
            payload = await AuthHandler.validate_current_user(payload)
        except Exception:
            logger.exception("Current-user authorization lookup failed on proxy route")
            return JSONResponse(
                status_code=503,
                content={"error": "Authorization service is temporarily unavailable"},
            )
        if not payload:
            return JSONResponse(
                status_code=401,
                content={"error": "Your session is no longer valid. Please sign in again."},
            )

    if request.query_params:
        forwarded = request.query_params
        if token_from_query:
            # The gateway has authenticated the caller; never pass the JWT upstream
            # (it would end up in service access logs).
            forwarded = httpx.QueryParams([(k, v) for k, v in forwarded.multi_items() if k != "token"])
        if forwarded:
            target_url += f"?{forwarded}"

    # Build outgoing headers — strip hop-by-hop, inject auth headers explicitly
    skip = {"host", "content-length", "x-user-id", "x-user-role", "x-tenant-id", "x-user-timezone", "x-internal-secret"}
    headers = {k: v for k, v in request.headers.items() if k.lower() not in skip}
    if payload:
        headers["x-user-id"] = payload.get("sub", "")
        headers["x-user-role"] = payload.get("role", "MEMBER")
        headers["x-tenant-id"] = payload.get("tenant_id", settings.DEFAULT_TENANT_ID)
        try:
            timezone_resolution = resolve_timezone(
                profile_timezone=payload.get("timezone"),
                profile_confirmed=bool(payload.get("timezone_confirmed", False)),
                requested_timezone=request.headers.get("x-user-timezone"),
                default_timezone=settings.DEFAULT_USER_TIMEZONE,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        headers["x-user-timezone"] = timezone_resolution.timezone
        headers["x-user-timezone-source"] = timezone_resolution.source
        headers["x-user-timezone-confirmed"] = "true" if timezone_resolution.confirmed else "false"
        headers["x-internal-secret"] = settings.INTERNAL_SECRET

    body = await request.body()
    input_error = _chat_payload_limit_error(full_path, request.method, body)
    if input_error is not None:
        return input_error
    client = get_client()

    if full_path.rstrip("/") == _STREAM_PATH:
        if request.method == "POST":
            user_id = payload.get("sub", "") if payload else ""
            allowed, retry_after = await _check_rate_limit(user_id)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"error": "Too many requests. Please wait before sending another message."},
                    headers={"Retry-After": str(retry_after)},
                )

        # Open the upstream stream first so its real status is known before any
        # response bytes are committed to the client.
        upstream_request = client.build_request(request.method, target_url, headers=headers, content=body)
        try:
            upstream = await client.send(upstream_request, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            logger.error("Upstream unreachable: %s", target_url)
            return JSONResponse(status_code=503, content={"error": "Upstream service unavailable"})
        except Exception as e:
            logger.exception("Proxy stream error: %s", e)
            return JSONResponse(status_code=502, content={"error": "Bad gateway"})

        if upstream.status_code >= 400:
            try:
                raw = await upstream.aread()
            finally:
                await upstream.aclose()
            try:
                content = json.loads(raw)
            except Exception:
                content = {"message": raw.decode("utf-8", "replace")}
            return JSONResponse(status_code=upstream.status_code, content=content)

        async def stream_gen():
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            except httpx.HTTPError as exc:
                logger.warning("Upstream stream interrupted error_type=%s", type(exc).__name__)
            finally:
                await upstream.aclose()

        return StreamingResponse(
            stream_gen(),
            status_code=upstream.status_code,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        resp = await client.request(request.method, target_url, headers=headers, content=body, follow_redirects=False)
        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            return RedirectResponse(url=resp.headers["location"], status_code=resp.status_code)
        if resp.status_code == 204 or not resp.content:
            from starlette.responses import Response as RawResponse
            return RawResponse(status_code=resp.status_code)
        try:
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        except Exception:
            return JSONResponse(status_code=resp.status_code, content={"message": resp.text})
    except httpx.ConnectError:
        logger.error("Upstream unreachable: %s", target_url)
        return JSONResponse(status_code=503, content={"error": "Upstream service unavailable"})
    except Exception as e:
        logger.exception("Proxy error: %s", e)
        return JSONResponse(status_code=502, content={"error": "Bad gateway"})
