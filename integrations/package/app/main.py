import os
import logging
import logging.config
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sharedlib.db.tenant import TenantMiddleware
from package.app.settings import settings
from package.app.handlers.integration_handlers import router
from package.app.handlers.webhook_handlers import router as webhook_router
from package.app.mcp.server import router as mcp_router
from package.app.mcp.oauth import router as oauth_router
from sharedlib.logging_config import get_logging_config
from sharedlib.security import assert_production_secrets

logging.config.dictConfig(
    get_logging_config(settings.LOG_LEVEL, settings.JSON_FORMAT, api=True)
)
logger = logging.getLogger("main")

app = FastAPI(
    title="Whitelotus — Integrations Service",
    version="1.0.0",
    docs_url="/docs" if settings.DEVELOP else None,
    redoc_url=None,
)



@app.on_event("startup")
async def _check_production_secrets() -> None:
    assert_production_secrets({
        "INTERNAL_SECRET": settings.INTERNAL_SECRET,
        "JWT_SECRET_KEY": settings.JWT_SECRET_KEY,
        "TOKEN_ENCRYPTION_KEY": os.getenv("TOKEN_ENCRYPTION_KEY"),
    })

@app.on_event("shutdown")
async def _close_pooled_http_clients() -> None:
    try:
        from sharedlib.http_client import close_all
        await close_all()
    except Exception as exc:
        logger.warning("integrations_http_client_shutdown_cleanup_failed type=%s", type(exc).__name__)

app.add_middleware(TenantMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[h.strip() for h in settings.ALLOWED_HOSTS.split(",") if h.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/integrations-svc", tags=["integrations"])
app.include_router(webhook_router, prefix="/api/integrations-svc", tags=["webhooks"])
app.include_router(mcp_router, tags=["mcp"])
app.include_router(oauth_router, tags=["oauth"])


@app.get("/health", include_in_schema=False)
async def health():
    """Unauthenticated liveness/readiness endpoint for Compose and deployment."""
    return {"status": "ok", "service": "integrations"}


def dev():
    uvicorn.run("package.app.main:app", host="0.0.0.0", port=8006, reload=True)


def prod():
    uvicorn.run(
        "package.app.main:app",
        host="0.0.0.0",
        port=8006,
        limit_concurrency=max(8, int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "12"))),
        backlog=max(16, int(os.getenv("UVICORN_BACKLOG", "32"))),
        timeout_keep_alive=max(1, int(os.getenv("UVICORN_KEEPALIVE_SECONDS", "5"))),
        access_log=True,
        log_level=settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    dev() if settings.DEVELOP else prod()
