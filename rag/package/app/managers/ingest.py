"""Lean CPU ingestion: chunk -> batched embeddings -> PgVector."""
from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from typing import Optional
from package.app.settings import settings
from package.app.managers.vector_store import embed, get_pool

logger = logging.getLogger(__name__)


def _iter_chunk_text(text: str):
    """Yield overlapping chunks without materializing every word/chunk at once."""
    size = max(settings.RAG_CHUNK_SIZE, 50)
    overlap = min(settings.RAG_CHUNK_OVERLAP, size // 3)
    step = max(1, size - overlap)
    window: list[str] = []
    emitted_full_window = False
    for match in re.finditer(r"\S+", text):
        window.append(match.group(0))
        if len(window) == size:
            yield " ".join(window)
            emitted_full_window = True
            window = window[step:]
    # The remaining overlap is already covered by the last full chunk. Emit a
    # final window only when it contains at least one new word.
    if window and (not emitted_full_window or len(window) > overlap):
        chunk = " ".join(window).strip()
        if chunk:
            yield chunk


def _chunk_text(text: str) -> list[str]:
    """Compatibility wrapper for older internal callers."""
    return list(_iter_chunk_text(text))


_PACKABLE_ELEMENTS = {"heading", "paragraph"}


def _iter_packed_segments(segments: list[dict]):
    """Pack DOCX prose lazily while preserving non-prose citation boundaries."""
    size = max(settings.RAG_CHUNK_SIZE, 50)
    buf: list[str] = []
    words = 0
    first_meta: dict = {}
    heading = ""

    def flush() -> dict | None:
        nonlocal buf, words, first_meta
        if not buf:
            return None
        metadata = dict(first_meta)
        if heading:
            metadata.setdefault("heading", heading[:200])
        item = {"text": "\n\n".join(buf), "metadata": metadata}
        buf, words, first_meta = [], 0, {}
        return item

    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        metadata = dict(segment.get("metadata") or {})
        element = metadata.get("element")
        if element not in _PACKABLE_ELEMENTS:
            packed = flush()
            if packed:
                yield packed
            yield {"text": text, "metadata": metadata}
            continue
        n_words = len(text.split())
        if element == "heading":
            packed = flush()
            if packed:
                yield packed
            heading = text
        elif buf and words + n_words > size:
            packed = flush()
            if packed:
                yield packed
            if heading:
                buf, words = [heading], len(heading.split())
        if not first_meta:
            first_meta = metadata
        buf.append(text)
        words += n_words
    packed = flush()
    if packed:
        yield packed


def _pack_segments(segments: list[dict]) -> list[dict]:
    """Compatibility wrapper retained for existing callers."""
    return list(_iter_packed_segments(segments))


def compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def ingest_text_with_id(
    text: str,
    source: str,
    doc_id: str,
    user_id: Optional[str] = None,
    page_chunks: Optional[list[tuple[str, int]]] = None,
    segments: Optional[list[dict]] = None,
) -> tuple[str, int]:
    """Chunk, embed and insert incrementally with a fixed in-memory batch."""
    if segments:
        content_iter = (
            (chunk, dict(segment.get("metadata") or {}))
            for segment in _iter_packed_segments(segments)
            for chunk in _iter_chunk_text(str(segment.get("text") or ""))
        )
    elif page_chunks:
        content_iter = (
            (chunk, {"page": page_num})
            for page_text, page_num in page_chunks
            for chunk in _iter_chunk_text(str(page_text))
        )
    else:
        content_iter = ((chunk, {}) for chunk in _iter_chunk_text(text))

    batch_size = max(1, min(int(settings.EMBED_BATCH_SIZE), 8))
    pool = await get_pool()
    chunk_count = 0
    batch: list[tuple[str, dict]] = []

    async with pool.acquire() as conn:
        async def flush_batch() -> None:
            nonlocal chunk_count, batch
            if not batch:
                return
            texts = [chunk_text for chunk_text, _ in batch]
            # ONNX inference is synchronous and CPU-bound. Run it off the vector
            # event loop so asyncpg can continue servicing its connection safely.
            embedding_started = time.perf_counter()
            embeddings = await asyncio.to_thread(embed, texts, is_query=False)
            embedding_ms = int((time.perf_counter() - embedding_started) * 1000)
            first_index = chunk_count
            rows = [
                (
                    f"{doc_id}_{first_index + offset}", doc_id, source,
                    first_index + offset, chunk_text,
                    f"[{','.join(str(v) for v in embeddings[offset])}]", user_id,
                    metadata.get("page"), json.dumps(metadata, ensure_ascii=False),
                )
                for offset, (chunk_text, metadata) in enumerate(batch)
            ]
            insert_started = time.perf_counter()
            await conn.executemany(
                f"""
                    INSERT INTO {settings.PGVECTOR_TABLE}
                        (chunk_id, doc_id, source, chunk_index, content, embedding, user_id, page_number, metadata)
                    VALUES ($1,$2,$3,$4,$5,$6::vector,$7,$8,$9::jsonb)
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                rows,
            )
            insert_ms = int((time.perf_counter() - insert_started) * 1000)
            logger.info(
                "rag_embedding_batch_completed doc_id=%s batch_size=%d first_chunk=%d "
                "embedding_ms=%d vector_insert_ms=%d",
                doc_id, len(batch), first_index, embedding_ms, insert_ms,
            )
            chunk_count += len(batch)
            batch = []

        for item in content_iter:
            batch.append(item)
            if len(batch) >= batch_size:
                await flush_batch()
        await flush_batch()

    if chunk_count == 0:
        raise ValueError("No content to ingest after chunking.")
    return doc_id, chunk_count


async def ingest_text(text: str, source: str, user_id: Optional[str] = None) -> tuple[str, int]:
    return await ingest_text_with_id(text, source, str(uuid.uuid4()), user_id=user_id)


async def delete_document(doc_id: str, tenant_id: str) -> int:
    """Delete chunks only when metadata proves the document belongs to tenant_id."""
    if not doc_id or not tenant_id:
        raise ValueError("doc_id and tenant_id are required")
    pool = await get_pool()
    async with pool.acquire() as conn:
        result = await conn.execute(
            f"""DELETE FROM {settings.PGVECTOR_TABLE} AS chunk
                USING documents AS document
                WHERE chunk.doc_id = $1
                  AND document.doc_id = chunk.doc_id
                  AND document.tenant_id = $2""",
            doc_id, tenant_id,
        )
    return int(result.split()[-1])
