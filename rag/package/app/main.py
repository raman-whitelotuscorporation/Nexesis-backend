import asyncio
import logging
import logging.config
import os

from package.app.settings import settings
from package.app.managers.vector_store import get_pool, close_pool, _get_model
from sharedlib.communication import listen
from sharedlib.logging_config import get_logging_config
from sharedlib.security import verify_message_sig, _is_production_environment

import package.app.handlers.rag_handlers  # noqa: F401

logging.config.dictConfig(
    get_logging_config(settings.LOG_LEVEL, settings.JSON_FORMAT, api=False)
)
logger = logging.getLogger("main")

_PLACEHOLDER_SECRET = "change-me-internal-secret"


def _make_sig_verifier():
    """Return a pre-message hook that verifies HMAC signatures on RAG messages.

    Behaviour:
    - If INTERNAL_SECRET is a placeholder: always pass (development mode).
    - If RAG_SIG_REQUIRED=false (default): warn on missing/invalid sig, pass.
    - If RAG_SIG_REQUIRED=true: reject messages with missing/invalid sig.
    """
    secret = settings.INTERNAL_SECRET
    sig_required = settings.RAG_SIG_REQUIRED
    is_placeholder = not secret.strip() or secret.strip().casefold() == _PLACEHOLDER_SECRET

    def verify(data: dict, meta: dict, corr_id: str) -> bool:
        if is_placeholder:
            return True
        request = data.get("request") or {}
        method = str(data.get("method") or "")
        user_id = str(request.get("user_id") or "")
        tenant_id = str(request.get("tenant_id") or "")
        supplied_sig = str(meta.get("x-wl-sig") or "")
        valid = verify_message_sig(secret, supplied_sig, method, user_id, tenant_id, corr_id)
        if not valid:
            if sig_required:
                logger.warning(
                    "rag_sig_rejected method=%s corr_id=%s sig_required=true",
                    method, corr_id,
                )
                return False
            logger.warning(
                "rag_sig_missing_or_invalid method=%s corr_id=%s sig_required=false "
                "(set RAG_SIG_REQUIRED=true to enforce)",
                method, corr_id,
            )
        return True

    return verify


async def main():
    logger.info("RAG service starting...")
    # Pre-load embedding model (downloads ONNX weights on first run, ~130MB)
    await asyncio.get_event_loop().run_in_executor(None, _get_model)
    await get_pool()
    logger.info(
        "RAG service ready — exchange=%s queue=%s sig_required=%s",
        settings.EXCHANGE_RAG, settings.QUEUE_RAG, settings.RAG_SIG_REQUIRED,
    )
    try:
        # Keep large extraction/OCR/embedding jobs on a separate durable queue.
        # Otherwise one 120-page PDF would occupy the shared RAG queue and delay
        # chat retrieval/search RPCs for the duration of the ingestion.
        await asyncio.gather(
            listen(
                exchange=settings.EXCHANGE_RAG,
                exchange_type=settings.EXCHANGE_TYPE_RAG,
                queue=settings.QUEUE_RAG,
                pre_message_hook=_make_sig_verifier(),
                prefetch_count=2,
                ready_file=os.getenv("RABBIT_READY_FILE", "/tmp/rag-rabbit-ready"),
            ),
            listen(
                exchange=settings.EXCHANGE_RAG_INGEST,
                exchange_type=settings.EXCHANGE_TYPE_RAG,
                queue=settings.QUEUE_RAG_INGEST,
                pre_message_hook=_make_sig_verifier(),
                prefetch_count=1,
                ready_file=os.getenv("RAG_INGEST_READY_FILE", "/tmp/rag-ingest-rabbit-ready"),
            ),
        )
    finally:
        from package.app.managers.retriever import close_search_cache
        await close_search_cache()
        await close_pool()


def dev():
    asyncio.run(main())


def prod():
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
