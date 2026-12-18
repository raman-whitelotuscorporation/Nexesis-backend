import os
"""
rest_api/main.py — API Gateway
"""
import inspect
import logging
import logging.config
import time
import uuid
import uvicorn
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError, HTTPException
from fastapi.middleware import Middleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware

from package.app.settings import settings
from package.app import api as a_app
from package.app.api.proxy import close_proxy_clients
from package.app.cache.base import close_cache
from package.app.schemas import BaseResponseSchema, ValidationErrorResponseSchema
from sharedlib.api.exception import CustomHTTPException
from sharedlib.api.limiter import FastAPILimiter
from sharedlib.logging_config import get_logging_config

logging.config.dictConfig(
    get_logging_config(settings.LOG_LEVEL, settings.JSON_FORMAT, api=True)
)
logger = logging.getLogger("main")

API_STR = settings.API_ROOT

allowed_hosts = settings.ALLOWED_HOSTS
if allowed_hosts != "*":
    allowed_hosts = allowed_hosts.split(",")


# ── Sentry (optional) ─────────────────────────────────────────────────────────

if settings.SENTRY_ENABLED and settings.SENTRY_URL:
    try:
        import sentry_sdk
        sentry_sdk.init(
            dsn=settings.SENTRY_URL,
            release=settings.APP_VERSION,
            environment=os.getenv("APP_ENV", "development"),
            send_default_pii=True,
        )
        logger.info("Sentry initialised.")
    except Exception:
        logger.warning("Sentry init failed — continuing without it.")


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Mirrors Devops_testing lifespan:
      - Init FastAPILimiter with Redis on startup
      - Close limiter + httpx client on shutdown
    """
    from sharedlib.security import assert_production_secrets
    assert_production_secrets({
        "INTERNAL_SECRET": settings.INTERNAL_SECRET,
        "JWT_SECRET_KEY": settings.JWT_SECRET_KEY,
        "TOKEN_ENCRYPTION_KEY": os.getenv("TOKEN_ENCRYPTION_KEY"),
    })
    logger.info("Nexesis Gateway starting.")
    redis_connection = redis.from_url(
        settings.LIMITER_REDIS_URI, encoding="utf-8", decode_responses=True
    )
    await FastAPILimiter.init(
        redis_connection, enabled=settings.RATE_LIMITER_ENABLED
    )
    try:
        yield
    finally:
        try:
            await FastAPILimiter.close()
        finally:
            await close_proxy_clients()
            await close_cache()
            logger.info("Gateway shutting down.")


# ── Exception handlers ────────────────────────────────────────────────────────

async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = {}
    message = "Validation error."
    for item in exc.errors():
        item_key = ".".join(
            str(k) for k in item["loc"]
            if str(k) not in ("body", "query", "path")
        )
        if not item_key and len(exc.errors()) == 1:
            message = item["msg"]
            break
        errors[item_key] = item["msg"]
    if errors and message == "Validation error.":
        first = next(iter(errors.values()), None)
        if first:
            message = first
    return JSONResponse(
        content={"message": message},
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
    )


async def http_exception_handler(request: Request, exc: HTTPException):
    if exc.status_code == 429:
        message = "Too many requests."
    elif exc.status_code == 404:
        message = "Not found."
    else:
        message = exc.detail
    return JSONResponse(
        content=jsonable_encoder(BaseResponseSchema(message=message)),
        status_code=exc.status_code,
    )


async def custom_exception_handler(request: Request, exc: CustomHTTPException):
    msg = exc.message or ""
    content: dict = {"message": msg}
    if exc.errors:
        content["errors"] = exc.errors
    if exc.special_code:
        content["special_code"] = exc.special_code
    return JSONResponse(status_code=exc.status_code, content=content)


async def exception_handler(request: Request, exc: Exception):
    """Mirrors Devops_testing: 500 with CORS headers preserved."""
    logger.exception("Unhandled exception on %s: %s", request.url, exc)
    response = JSONResponse(
        content={"message": "Internal server error."}, status_code=500
    )
    origin = request.headers.get("origin")
    if origin:
        cors = CORSMiddleware(
            app=app,
            allow_origins=allowed_hosts,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        response.headers.update(cors.simple_headers)
        has_cookie = "cookie" in request.headers
        if cors.allow_all_origins and has_cookie:
            response.headers["Access-Control-Allow-Origin"] = origin
        elif not cors.allow_all_origins and cors.is_allowed_origin(origin=origin):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers.add_vary_header("Origin")
    return response


# ── Custom middlewares ────────────────────────────────────────────────────────

class StripErrorsMiddleware(BaseHTTPMiddleware):
    """
    Mirrors Devops_testing StripErrorsMiddleware:
    Removes 'errors' key from successful JSON responses only.
    Preserves 'errors' on 4xx/5xx for field-level client feedback.
    Skips SSE / streaming responses entirely.
    """
    async def dispatch(self, request: Request, call_next):
        import json
        response = await call_next(request)
        content_type = response.headers.get("content-type", "")
        # Never buffer SSE or non-JSON responses
        if "text/event-stream" in content_type or "application/json" not in content_type:
            return response
        if response.status_code >= 400:
            return response
        if hasattr(response, "body_iterator"):
            body = b""
            async for chunk in response.body_iterator:
                body += chunk if isinstance(chunk, bytes) else chunk.encode()
            try:
                data = json.loads(body)
                if isinstance(data, dict) and "errors" in data:
                    del data["errors"]
                elif (
                    isinstance(data, dict)
                    and "data" in data
                    and isinstance(data["data"], dict)
                    and "errors" in data["data"]
                ):
                    del data["data"]["errors"]
                new_response = JSONResponse(status_code=response.status_code, content=data)
                # Copy all original headers (Set-Cookie, etc.) to the new response
                for header_name, header_value in response.headers.items():
                    if header_name.lower() not in ("content-length", "content-type"):
                        new_response.headers.append(header_name, header_value)
                return new_response
            except (json.JSONDecodeError, UnicodeDecodeError):
                from starlette.responses import Response as RawResponse
                return RawResponse(
                    content=body,
                    status_code=response.status_code,
                    media_type=response.media_type,
                )
        return response


class RequestObservabilityMiddleware(BaseHTTPMiddleware):
    """Attach a request ID and record response-start latency without buffering SSE."""

    async def dispatch(self, request: Request, call_next):
        supplied_id = request.headers.get("x-request-id", "").strip()
        request_id = supplied_id[:128] if supplied_id and supplied_id.isascii() else str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "http_request_failed request_id=%s method=%s path=%s duration_ms=%d",
                request_id, request.method, request.url.path,
                int((time.perf_counter() - started) * 1000),
            )
            raise
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_response_started request_id=%s method=%s path=%s status_code=%d duration_ms=%d",
            request_id, request.method, request.url.path, response.status_code,
            int((time.perf_counter() - started) * 1000),
        )
        return response


# ── Middleware stack ──────────────────────────────────────────────────────────

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=allowed_hosts,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    ),
    Middleware(StripErrorsMiddleware),
    Middleware(RequestObservabilityMiddleware),
]


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Nexesis — Gateway",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    middleware=middleware,
    debug=settings.DEVELOP,
    swagger_ui_parameters={"persistAuthorization": True},
    docs_url="/api/docs" if settings.DEVELOP else None,
    redoc_url=None,
    exception_handlers={
        RequestValidationError: validation_exception_handler,
        CustomHTTPException:    custom_exception_handler,
        HTTPException:          http_exception_handler,
        Exception:              exception_handler,
    },
    responses={
        404: {"model": BaseResponseSchema},
        422: {"description": "Validation Error", "model": ValidationErrorResponseSchema},
    },
)

# ── Auto-include all *_router (proxy_router always last) ──────────────────────
# Mirrors Devops_testing: inspect.getmembers scans api/__init__.py exports.
for name, obj in inspect.getmembers(a_app):
    if "_router" in name and name != "proxy_router":
        app.include_router(obj, prefix=API_STR)

# proxy_router is a catch-all — must be registered last
app.include_router(a_app.proxy_router, prefix=API_STR)

# Re-register exception handlers after include_router (mirrors Devops_testing)
app.add_exception_handler(HTTPException, http_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(CustomHTTPException, custom_exception_handler)
app.add_exception_handler(Exception, exception_handler)


# ── Entry points ──────────────────────────────────────────────────────────────

def dev():
    uvicorn.run(
        "package.app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
        reload_dirs=["./", "../sharedlib/"],
    )


def prod():
    uvicorn.run(
        "package.app.main:app",
        host="0.0.0.0",
        port=8000,
        log_level=settings.LOG_LEVEL.lower(),
        forwarded_allow_ips="*",
        limit_concurrency=max(8, int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "32"))),
        backlog=max(16, int(os.getenv("UVICORN_BACKLOG", "64"))),
        timeout_keep_alive=max(1, int(os.getenv("UVICORN_KEEPALIVE_SECONDS", "5"))),
        access_log=True,
        headers=[
            ("server", "Apache"),
            ("X-Frame-Options", "SAMEORIGIN"),
            ("X-XSS-Protection", "1; mode=block"),
            ("X-Content-Type-Options", "nosniff"),
            ("Strict-Transport-Security", "max-age=15768000; includeSubDomains"),
            ("Referrer-Policy", "no-referrer-when-downgrade"),
            ("Content-Security-Policy", "frame-ancestors 'self'"),
        ],
    )


if __name__ == "__main__":
    logger.info("Nexesis Gateway up and running!")
    dev() if settings.DEVELOP else prod()
