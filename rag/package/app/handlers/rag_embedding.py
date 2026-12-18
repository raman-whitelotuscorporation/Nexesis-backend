"""Purpose-aware embedding RPC used by the memory services."""
from __future__ import annotations

import logging
import math
import time
import threading

from sharedlib.base import BaseHandler
from sharedlib.responses import ServiceResponse
from package.app.handlers._tenant import require_tenant
from package.app.managers.vector_store import _get_model
from package.app.settings import settings

logger = logging.getLogger(__name__)

_MAX_TEXTS = 32
_MAX_TEXT_CHARS = 1000
_EMBEDDING_INFERENCE_LOCK = threading.Lock()


class EmbedTextsHandler(BaseHandler):
    @staticmethod
    def name():
        return "embed_texts"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id, tenant_error = require_tenant(request)
        if tenant_error is not None:
            return tenant_error
        user_id = str(request.get("user_id") or "").strip()
        if not user_id:
            return ServiceResponse(400, "user_id is required")

        purpose = str(request.get("purpose") or "")
        if purpose not in {"query", "passage"}:
            return ServiceResponse(400, "purpose must be 'query' or 'passage'")
        texts = request.get("texts")
        if not isinstance(texts, list) or not texts:
            return ServiceResponse(400, "texts must be a non-empty list")
        if len(texts) > _MAX_TEXTS:
            return ServiceResponse(400, "at most 32 texts may be embedded per call")
        if any(
            not isinstance(value, str) or not value.strip() or len(value) > _MAX_TEXT_CHARS
            for value in texts
        ):
            return ServiceResponse(400, "each text must be non-empty and at most 1000 characters")

        # Runs in the handler-executor thread, not the asyncpg/vector event loop.
        # Allow one CPU-bound ONNX inference at a time; additional RPCs fail fast
        # instead of occupying every handler worker after a caller has timed out.
        if not _EMBEDDING_INFERENCE_LOCK.acquire(blocking=False):
            return ServiceResponse(503, "Embedding service is busy")
        started = time.monotonic()
        try:
            if int(settings.EMBED_DIM) != 384:
                return ServiceResponse(500, "Embedding dimension must be 384")
            model = _get_model()
            encoded = model.query_embed(texts) if purpose == "query" else model.embed(texts)
            embeddings = []
            for vector in encoded:
                values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
                values = [float(component) for component in values]
                if len(values) != 384 or not all(math.isfinite(v) for v in values):
                    raise ValueError("Embedding model returned an invalid vector")
                embeddings.append(values)
            if len(embeddings) != len(texts):
                raise ValueError("Embedding model returned an incomplete batch")
        except Exception as exc:
            logger.warning(
                "rag_embedding_failed purpose=%s corr_id=%s error_type=%s",
                purpose, corr_id, type(exc).__name__,
            )
            return ServiceResponse(502, "Embedding generation failed")
        finally:
            _EMBEDDING_INFERENCE_LOCK.release()
        logger.info(
            "rag_embedding_ok purpose=%s count=%d ms=%d",
            purpose, len(texts), int((time.monotonic() - started) * 1000),
        )

        return ServiceResponse(200, {
            "embeddings": embeddings,
            "dimension": 384,
        })
