"""Bounded, authenticated RPC client for the RAG embedding handler."""
from __future__ import annotations

import asyncio
import math
import os
import threading
import time
import uuid
from typing import Literal

from sharedlib.communication import acall_service
from sharedlib.security import compute_message_sig

EMBED_DIM = 384
MAX_EMBED_TEXTS = 32
MAX_EMBED_TEXT_CHARS = 1000
EMBEDDING_TIMEOUT_SECONDS = 3.0


class EmbeddingClientError(RuntimeError):
    """Raised when the RAG embedding RPC fails or returns invalid vectors."""


class EmbeddingClientBusy(EmbeddingClientError):
    """Raised when RAG is already running its single bounded inference."""


_CIRCUIT_LOCK = threading.Lock()
_CIRCUIT_FAILURES = 0
_CIRCUIT_OPEN_UNTIL = 0.0
_CIRCUIT_PROBE_IN_FLIGHT = False
_CIRCUIT_FAILURE_THRESHOLD = 3
_CIRCUIT_OPEN_SECONDS = 60.0


def is_embedding_circuit_open() -> bool:
    """Return whether calls must currently fail fast, including an active probe."""
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        return _CIRCUIT_OPEN_UNTIL > now or (_CIRCUIT_OPEN_UNTIL > 0 and _CIRCUIT_PROBE_IN_FLIGHT)


def _begin_embedding_call() -> bool:
    """Acquire the single half-open probe when the 60-second cooldown expires."""
    global _CIRCUIT_PROBE_IN_FLIGHT
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        if _CIRCUIT_OPEN_UNTIL > now:
            raise EmbeddingClientError("RAG embedding circuit is open")
        if _CIRCUIT_OPEN_UNTIL > 0:
            if _CIRCUIT_PROBE_IN_FLIGHT:
                raise EmbeddingClientError("RAG embedding circuit probe is in progress")
            _CIRCUIT_PROBE_IN_FLIGHT = True
            return True
        return False


def _embedding_call_succeeded() -> None:
    global _CIRCUIT_FAILURES, _CIRCUIT_OPEN_UNTIL, _CIRCUIT_PROBE_IN_FLIGHT
    with _CIRCUIT_LOCK:
        _CIRCUIT_FAILURES = 0
        _CIRCUIT_OPEN_UNTIL = 0.0
        _CIRCUIT_PROBE_IN_FLIGHT = False


def _embedding_call_failed() -> None:
    global _CIRCUIT_FAILURES, _CIRCUIT_OPEN_UNTIL, _CIRCUIT_PROBE_IN_FLIGHT
    now = time.monotonic()
    with _CIRCUIT_LOCK:
        _CIRCUIT_FAILURES += 1
        if _CIRCUIT_PROBE_IN_FLIGHT or _CIRCUIT_FAILURES >= _CIRCUIT_FAILURE_THRESHOLD:
            _CIRCUIT_OPEN_UNTIL = now + _CIRCUIT_OPEN_SECONDS
            _CIRCUIT_FAILURES = _CIRCUIT_FAILURE_THRESHOLD
        _CIRCUIT_PROBE_IN_FLIGHT = False


def _embedding_probe_cancelled() -> None:
    global _CIRCUIT_PROBE_IN_FLIGHT
    with _CIRCUIT_LOCK:
        _CIRCUIT_PROBE_IN_FLIGHT = False


def _validate_texts(texts: list[str]) -> list[str]:
    if not isinstance(texts, (list, tuple)):
        raise EmbeddingClientError("texts must be a list of strings")
    if not texts:
        return []
    if len(texts) > MAX_EMBED_TEXTS:
        raise EmbeddingClientError("at most 32 texts may be embedded per call")
    validated: list[str] = []
    for value in texts:
        if not isinstance(value, str) or not value.strip():
            raise EmbeddingClientError("each embedding input must be a non-empty string")
        if len(value) > MAX_EMBED_TEXT_CHARS:
            raise EmbeddingClientError("each embedding input must be at most 1000 characters")
        validated.append(value)
    return validated


def _validate_embeddings(value: object, expected_count: int) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != expected_count:
        raise EmbeddingClientError("RAG returned an invalid embedding batch")
    result: list[list[float]] = []
    for vector in value:
        if not isinstance(vector, (list, tuple)) or len(vector) != EMBED_DIM:
            raise EmbeddingClientError("RAG returned an embedding with an invalid dimension")
        try:
            converted = [float(component) for component in vector]
        except (TypeError, ValueError, OverflowError) as exc:
            raise EmbeddingClientError("RAG returned a non-numeric embedding") from exc
        if not all(math.isfinite(component) for component in converted):
            raise EmbeddingClientError("RAG returned a non-finite embedding")
        result.append(converted)
    return result


async def embed_texts(
    texts: list[str],
    *,
    purpose: Literal["query", "passage"],
    user_id: str,
    tenant_id: str,
) -> list[list[float]]:
    """Embed up to 32 bounded texts through RAG using the request identity HMAC."""
    validated_texts = _validate_texts(texts)
    if not validated_texts:
        return []
    if purpose not in {"query", "passage"}:
        raise EmbeddingClientError("purpose must be 'query' or 'passage'")

    normalized_user_id = str(user_id or "").strip()
    normalized_tenant_id = str(tenant_id or "").strip()
    if not normalized_user_id or not normalized_tenant_id:
        raise EmbeddingClientError("user_id and tenant_id are required for embedding")

    secret = os.getenv("INTERNAL_SECRET", "").strip()
    if not secret:
        raise EmbeddingClientError("RAG embedding authentication is not configured")

    corr_id = uuid.uuid4().hex
    method = "embed_texts"
    signature = compute_message_sig(
        secret, method, normalized_user_id, normalized_tenant_id, corr_id,
    )
    request_data = {
        "method": method,
        "request": {
            "texts": validated_texts,
            "purpose": purpose,
            "user_id": normalized_user_id,
            "tenant_id": normalized_tenant_id,
        },
    }
    destination = os.getenv("EXCHANGE_RAG", "wl_rag_exchange")
    source = os.getenv("EXCHANGE_CHAT", "wl_chat_exchange")

    probe = _begin_embedding_call()
    try:
        try:
            response = await asyncio.wait_for(
                acall_service(
                    request_data=request_data,
                    destination=destination,
                    source=source,
                    corr_id=corr_id,
                    timeout=EMBEDDING_TIMEOUT_SECONDS,
                    meta_extra={"x-wl-sig": signature},
                ),
                timeout=EMBEDDING_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            if probe:
                _embedding_probe_cancelled()
            raise
        except asyncio.TimeoutError as exc:
            raise EmbeddingClientError("RAG embedding request timed out") from exc
        except Exception as exc:
            raise EmbeddingClientError("RAG embedding request failed") from exc

        if not isinstance(response, dict):
            raise EmbeddingClientError("RAG embedding service returned an invalid response")
        try:
            status_code = int(response.get("code") or 500)
        except (TypeError, ValueError):
            raise EmbeddingClientError("RAG embedding service returned an invalid status") from None
        if status_code in {429, 503}:
            raise EmbeddingClientBusy("RAG embedding service is busy")
        if status_code != 200:
            raise EmbeddingClientError("RAG embedding service returned an error")
        payload = response.get("response")
        if not isinstance(payload, dict):
            raise EmbeddingClientError("RAG embedding service returned an invalid response")
        try:
            dimension = int(payload.get("dimension") or 0)
        except (TypeError, ValueError):
            raise EmbeddingClientError("RAG embedding service returned an invalid dimension") from None
        if dimension != EMBED_DIM:
            raise EmbeddingClientError("RAG embedding service returned an unexpected dimension")
        embeddings = _validate_embeddings(payload.get("embeddings"), len(validated_texts))
    except EmbeddingClientBusy:
        if probe:
            _embedding_probe_cancelled()
        raise
    except asyncio.CancelledError:
        if probe:
            _embedding_probe_cancelled()
        raise
    except Exception:
        _embedding_call_failed()
        raise
    _embedding_call_succeeded()
    return embeddings
