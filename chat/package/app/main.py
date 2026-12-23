import asyncio
import logging
import os
import logging.config
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sharedlib.db.tenant import TenantMiddleware
from package.app.settings import settings
from package.app.handlers.chat_handlers import router
from sharedlib.logging_config import get_logging_config

logging.config.dictConfig(
    get_logging_config(settings.LOG_LEVEL, settings.JSON_FORMAT, api=True)
)
logger = logging.getLogger("main")

# Import handler to register it in BaseHandler.sub_classes
from package.app.handlers.chat_stream import ChatStreamHandler  # noqa: F401


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sharedlib.security import assert_production_secrets
    assert_production_secrets({
        "INTERNAL_SECRET": settings.INTERNAL_SECRET,
        "JWT_SECRET_KEY": os.getenv("JWT_SECRET_KEY", "" if os.getenv("APP_ENV", "development").casefold() in {"prod", "production"} else "change-me-in-production"),
        "TOKEN_ENCRYPTION_KEY": os.getenv("TOKEN_ENCRYPTION_KEY"),
    })
    logger.info("Chat service starting.")
    from package.app.agent.agent import warmup
    from package.app.plugins.startup import (
        register_all_plugins,
        check_all_plugins,
        start_health_check_loop,
        stop_health_check_loop,
    )
    from sharedlib.communication.listen import listen

    register_all_plugins()
    await check_all_plugins()
    start_health_check_loop()
    await warmup()

    listener = asyncio.create_task(
        listen(exchange=settings.EXCHANGE_CHAT, queue="wl_chat_queue")
    )
    memory_worker_stop = asyncio.Event()
    from package.app.agent.memory_jobs import run_memory_processing_worker
    memory_workers = [
        asyncio.create_task(
            run_memory_processing_worker(memory_worker_stop, index), name=f"durable-memory-worker-{index}",
        )
        for index in range(max(1, int(settings.MEMORY_JOB_WORKERS)))
    ]
    logger.info("RabbitMQ listener started: exchange=%s", settings.EXCHANGE_CHAT)

    yield

    memory_worker_stop.set()
    try:
        await asyncio.wait_for(asyncio.gather(*memory_workers, return_exceptions=True), timeout=10.0)
    except asyncio.TimeoutError:
        for worker in memory_workers:
            worker.cancel()
        await asyncio.gather(*memory_workers, return_exceptions=True)
    listener.cancel()
    await asyncio.gather(listener, return_exceptions=True)
    stop_health_check_loop()
    # Persistent pools/clients are explicitly closed on application shutdown.
    close_errors: list[str] = []
    try:
        from package.app.plugins.lua_scripts import close_lua_manager
        await close_lua_manager()
    except Exception as exc:
        close_errors.append(type(exc).__name__)
    try:
        from sharedlib.http_client import close_all
        await close_all()
    except Exception as exc:
        close_errors.append(type(exc).__name__)
    if close_errors:
        logger.warning("chat_shutdown_cleanup_partial error_types=%s", sorted(set(close_errors)))
    logger.info("Chat service shutting down.")


app = FastAPI(
    title="Whitelotus — Chat Service",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.DEVELOP else None,
    redoc_url=None,
)

app.add_middleware(TenantMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/chat-svc", tags=["chat"])


def dev():
    uvicorn.run("package.app.main:app", host="0.0.0.0", port=8001, reload=True)


def prod():
    uvicorn.run(
        "package.app.main:app",
        host="0.0.0.0",
        port=8001,
        limit_concurrency=max(8, int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "12"))),
        backlog=max(16, int(os.getenv("UVICORN_BACKLOG", "32"))),
        timeout_keep_alive=max(1, int(os.getenv("UVICORN_KEEPALIVE_SECONDS", "5"))),
        access_log=True,
        log_level=settings.LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    dev() if settings.DEVELOP else prod()
