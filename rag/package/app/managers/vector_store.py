"""
vector_store.py — PgVector backend.
Embedding: fastembed BAAI/bge-small-en-v1.5 (ONNX Runtime, ~150MB, no PyTorch).
384-dim, CPU-only, no API key required.
"""
import asyncio
import concurrent.futures
import logging
import threading
from typing import Optional
import asyncpg
from sharedlib.db.tenant import scope_asyncpg
from fastembed import TextEmbedding
from package.app.settings import settings

logger = logging.getLogger(__name__)

_pool: Optional[asyncpg.Pool] = None
_embed_model: Optional[TextEmbedding] = None

# asyncpg pools are bound to the event loop on which they are created. RAG
# handlers are synchronous because RabbitMQ dispatches them through a thread
# executor, so they must not call asyncio.run() and create a fresh loop per
# request. Keep one long-lived loop for all PgVector async work.
_VECTOR_LOOP: Optional[asyncio.AbstractEventLoop] = None
_VECTOR_LOOP_THREAD: Optional[threading.Thread] = None
_VECTOR_LOOP_THREAD_ID: Optional[int] = None
_VECTOR_LOOP_READY = threading.Event()
_VECTOR_LOOP_LOCK = threading.Lock()


def _vector_loop_worker() -> None:
    global _VECTOR_LOOP, _VECTOR_LOOP_THREAD_ID
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    with _VECTOR_LOOP_LOCK:
        _VECTOR_LOOP = loop
        _VECTOR_LOOP_THREAD_ID = threading.get_ident()
        _VECTOR_LOOP_READY.set()
    try:
        loop.run_forever()
    finally:
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()
        with _VECTOR_LOOP_LOCK:
            _VECTOR_LOOP = None
            _VECTOR_LOOP_THREAD_ID = None
            _VECTOR_LOOP_READY.clear()


def _ensure_vector_loop() -> asyncio.AbstractEventLoop:
    global _VECTOR_LOOP_THREAD
    with _VECTOR_LOOP_LOCK:
        loop = _VECTOR_LOOP
        thread = _VECTOR_LOOP_THREAD
        if loop is not None and not loop.is_closed() and thread is not None and thread.is_alive():
            return loop
        _VECTOR_LOOP_READY.clear()
        _VECTOR_LOOP_THREAD = threading.Thread(
            target=_vector_loop_worker,
            name="wl-rag-async",
            daemon=True,
        )
        _VECTOR_LOOP_THREAD.start()
    if not _VECTOR_LOOP_READY.wait(timeout=10):
        raise RuntimeError("RAG async event loop did not start")
    loop = _VECTOR_LOOP
    if loop is None or loop.is_closed():
        raise RuntimeError("RAG async event loop is unavailable")
    return loop


def run_on_vector_loop(coro, timeout: float | None = None):
    """Run a PgVector coroutine on the single loop that owns the asyncpg pool."""
    loop = _ensure_vector_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return future.result(timeout=timeout)
    except (TimeoutError, concurrent.futures.TimeoutError):
        future.cancel()
        raise
    except BaseException:
        future.cancel()
        raise


def _get_model() -> TextEmbedding:
    global _embed_model
    if _embed_model is None:
        logger.info("Loading embedding model: %s", settings.EMBED_MODEL)
        _embed_model = TextEmbedding(
            model_name=settings.EMBED_MODEL,
            threads=max(1, int(settings.MAX_THREADS)),
        )
        logger.info("Embedding model loaded dim=%d", settings.EMBED_DIM)
    return _embed_model


def embed(texts: list[str], is_query: bool = False) -> list[list[float]]:
    model = _get_model()
    embeddings = list(model.embed(texts))
    return [e.tolist() for e in embeddings]


async def _get_pool_on_owner_loop() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=settings.PGVECTOR_DSN,
            min_size=settings.VECTOR_POOL_MIN_SIZE,
            max_size=settings.VECTOR_POOL_MAX_SIZE,
            setup=scope_asyncpg,
        )
        await _init_pgvector(_pool)
    return _pool


async def get_pool() -> asyncpg.Pool:
    owner_loop = _ensure_vector_loop()
    current_loop = asyncio.get_running_loop()
    if current_loop is owner_loop:
        return await _get_pool_on_owner_loop()

    future = asyncio.run_coroutine_threadsafe(_get_pool_on_owner_loop(), owner_loop)
    return await asyncio.wrap_future(future)


async def _init_pgvector(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        await conn.execute("RESET ROLE")  # schema setup must not run tenant-scoped
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
        await conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {settings.PGVECTOR_TABLE} (
                id          BIGSERIAL PRIMARY KEY,
                chunk_id    TEXT    NOT NULL UNIQUE,
                doc_id      TEXT    NOT NULL,
                source      TEXT    NOT NULL,
                chunk_index INTEGER NOT NULL,
                content     TEXT    NOT NULL,
                embedding   vector({settings.EMBED_DIM}),
                user_id     TEXT,
                page_number INTEGER,
                metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb
            )
        """)
        await conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{settings.PGVECTOR_TABLE}_doc_id ON {settings.PGVECTOR_TABLE} (doc_id)")
        await conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{settings.PGVECTOR_TABLE}_user_id ON {settings.PGVECTOR_TABLE} (user_id)")
        await conn.execute(f"ALTER TABLE {settings.PGVECTOR_TABLE} ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb")
        # Session migrations own the documents table, but RAG can start before
        # the migration container. Create the trigram index opportunistically.
        documents_exists = await conn.fetchval("SELECT to_regclass('public.documents')")
        if documents_exists:
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_source_trgm "
                "ON documents USING gin (lower(source) gin_trgm_ops)"
            )
            await conn.execute("DROP INDEX IF EXISTS uq_documents_user_content_hash")
            await conn.execute(
                # Rule: FAILED rows are excluded from uniqueness; PROCESSING rows are included.
                # This allows re-upload after failure but prevents duplicate in-flight ingestion.
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_tenant_user_content_hash "
                "ON documents (tenant_id, user_id, content_hash) "
                "WHERE content_hash IS NOT NULL AND status <> 'FAILED'"
            )
        await conn.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_{settings.PGVECTOR_TABLE}_embedding
            ON {settings.PGVECTOR_TABLE}
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """)
    logger.info("PgVector table '%s' ready.", settings.PGVECTOR_TABLE)


async def _close_pool_on_owner_loop() -> None:
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def close_pool() -> None:
    owner_loop = _VECTOR_LOOP
    if owner_loop is None or owner_loop.is_closed():
        return

    current_loop = asyncio.get_running_loop()
    if current_loop is owner_loop:
        await _close_pool_on_owner_loop()
        return

    future = asyncio.run_coroutine_threadsafe(_close_pool_on_owner_loop(), owner_loop)
    await asyncio.wrap_future(future)
    owner_loop.call_soon_threadsafe(owner_loop.stop)
    thread = _VECTOR_LOOP_THREAD
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=10)


async def count_chunks() -> int:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(f"SELECT COUNT(*) FROM {settings.PGVECTOR_TABLE}")
        return row[0]
