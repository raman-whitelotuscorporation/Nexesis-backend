"""Semantic index over a conversation's own messages.

Why: the verbatim window and the rolling summary cover "recent" and "gist".
Neither can answer "what was the codename I gave you at the start?" once that
turn has aged out. This module embeds every chat message after the response is
saved and, at the start of a turn, retrieves the few older messages most
relevant to the new question so the model can use them.

Privacy/safety posture (mirrors the episodic-memory layer):
* Honors the user's memory opt-out: no indexing and no retrieval when memory is off.
* Scoped by tenant, user AND session on every query.
* Vectors only; message text is read back from ``chat_messages`` at retrieval.
* Fail open: any embedding/database problem yields "no retrieved context".
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from sqlalchemy import text

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.chat.messages import decode_message
from sharedlib.embedding_client import embed_texts, is_embedding_circuit_open

logger = logging.getLogger(__name__)

_DIM = 384
_EMBED_CHARS = 1000
_MIN_INDEX_CHARS = 8
_INDEX_BATCH = 16
# Pages per call: a fresh turn needs 1; an existing long chat backfills ~256
# messages per turn instead of starving behind newest-first ordering.
_MAX_PAGES_PER_CALL = 16
_RETRIEVED_CONTENT_CHARS = 1200


def _vector_literal(values: list[float] | None) -> str | None:
    if not values or len(values) != _DIM:
        return None
    try:
        components = [float(v) for v in values]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(not (-1.0e10 < v < 1.0e10) for v in components):
        return None
    return "[" + ",".join(format(v, ".9g") for v in components) + "]"


def embedding_text(content: str) -> str:
    """Bound a message to the embedding input limit, keeping head and tail."""
    raw = " ".join(str(content or "").split())
    if len(raw) <= _EMBED_CHARS:
        return raw
    return raw[:600].rstrip() + " … " + raw[-(_EMBED_CHARS - 604):].lstrip()


def _enabled_sync(tenant_id: str, user_id: str) -> bool:
    """Whether this user's messages may be indexed/searched.

    Default: honors the user's memory opt-out. With
    ``MESSAGE_INDEX_HONORS_MEMORY_OPTOUT=false`` the index is treated as part of
    conversation context handling instead (still scoped to tenant, user and chat).
    """
    if not settings.MESSAGE_INDEX_HONORS_MEMORY_OPTOUT:
        return True
    from package.app.agent.episodic_memory import _memory_enabled_sync
    return bool(_memory_enabled_sync(tenant_id, user_id))


# ── indexing ────────────────────────────────────────────────────────────────────

def _load_unindexed_sync(
    session_id: str, tenant_id: str, user_id: str, limit: int, before_id: int | None = None,
) -> tuple[list[dict[str, Any]], int | None]:
    """Newest-first page of unindexed messages older than ``before_id``.

    Returns (indexable items oldest-first, smallest id scanned). Rows that cannot
    be indexed (structured/too short) are skipped but still advance the cursor, so
    they can never starve the backlog.
    """
    bound = "AND m.id < :before_id" if before_id else ""
    params: dict[str, Any] = {"session_id": session_id, "tenant_id": tenant_id, "user_id": user_id, "limit": limit}
    if before_id:
        params["before_id"] = int(before_id)
    with get_sync_session() as db:
        rows = db.execute(text(f"""
            SELECT m.id, m.role, m.content
            FROM chat_messages AS m
            JOIN chat_sessions AS s ON s.session_id = m.session_id
            LEFT JOIN chat_message_embeddings AS e ON e.message_id = m.id
            WHERE m.session_id = :session_id
              AND s.tenant_id = :tenant_id
              AND s.user_id = :user_id
              AND m.role IN ('user', 'assistant')
              AND e.message_id IS NULL
              {bound}
            ORDER BY m.id DESC
            LIMIT :limit
        """), params).mappings().all()
    items: list[dict[str, Any]] = []
    for row in reversed(rows):
        decoded = decode_message(row["content"], role=row["role"])
        if decoded is None or str(decoded.get("type") or "text") != "text":
            continue
        body = embedding_text(str(decoded.get("content") or ""))
        if len(body) >= _MIN_INDEX_CHARS:
            items.append({"id": int(row["id"]), "role": str(row["role"]), "text": body})
    return items, (min(int(r["id"]) for r in rows) if rows else None)


def _store_sync(session_id: str, tenant_id: str, user_id: str, rows: list[tuple[int, str, str]]) -> int:
    stored = 0
    with get_sync_session() as db:
        for message_id, role, vector in rows:
            result = db.execute(text("""
                INSERT INTO chat_message_embeddings
                    (message_id, session_id, tenant_id, user_id, role, embedding)
                SELECT :message_id, :session_id, :tenant_id, :user_id, :role, CAST(:vector AS vector)
                WHERE EXISTS (
                    SELECT 1 FROM chat_messages AS m
                    JOIN chat_sessions AS s ON s.session_id = m.session_id
                    WHERE m.id = :message_id AND m.session_id = :session_id
                      AND s.tenant_id = :tenant_id AND s.user_id = :user_id
                )
                ON CONFLICT (message_id) DO NOTHING
            """), {
                "message_id": message_id, "session_id": session_id, "tenant_id": tenant_id,
                "user_id": user_id, "role": role, "vector": vector,
            })
            stored += int(result.rowcount or 0)
        db.commit()
    return stored


async def index_session_messages(session_id: str, tenant_id: str, user_id: str, *, strict: bool = False) -> int:
    """Embed this session's not-yet-indexed messages. Returns how many were stored."""
    if not (settings.MESSAGE_INDEX_ENABLED and session_id and tenant_id and user_id) or user_id == "_legacy":
        return 0
    try:
        if is_embedding_circuit_open():
            if strict:
                raise RuntimeError("message_index_embedding_circuit_open")
            return 0
        if not await asyncio.to_thread(_enabled_sync, tenant_id, user_id):
            return 0
        stored = 0
        before_id: int | None = None
        for _page in range(_MAX_PAGES_PER_CALL):
            items, before_id = await asyncio.to_thread(
                _load_unindexed_sync, session_id, tenant_id, user_id, _INDEX_BATCH, before_id,
            )
            if before_id is None:
                break  # backlog drained
            if not items:
                continue
            vectors = await asyncio.wait_for(
                embed_texts([c["text"] for c in items], purpose="passage", tenant_id=tenant_id, user_id=user_id),
                timeout=max(3.0, float(settings.MEMORY_EMBEDDING_TIMEOUT_SECONDS) * 3),
            )
            rows: list[tuple[int, str, str]] = []
            for item, vector in zip(items, vectors):
                literal = _vector_literal(vector)
                if literal:
                    rows.append((item["id"], item["role"], literal))
            if rows:
                stored += await asyncio.to_thread(_store_sync, session_id, tenant_id, user_id, rows)
        if stored:
            logger.info("message_index_stored session=%s count=%d", session_id, stored)
        return stored
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("message_index_failed error_type=%s", type(exc).__name__)
        if strict:
            raise
        return 0


# ── retrieval ───────────────────────────────────────────────────────────────────

def _search_sync(
    session_id: str, tenant_id: str, user_id: str, vector: str,
    older_than_id: int | None, limit: int, cross_session: bool = False,
) -> list[dict[str, Any]]:
    """Nearest stored messages. ``cross_session`` widens the scope from this chat to
    all of the user's chats; the ``older_than`` bound then applies to THIS chat only
    (message ids are global, so other chats are not comparable by id)."""
    if cross_session:
        scope = "e.tenant_id = :tenant_id AND e.user_id = :user_id"
        bound = "AND (e.session_id <> :session_id OR m.id < :older_than)" if older_than_id else ""
    else:
        scope = "e.tenant_id = :tenant_id AND e.user_id = :user_id AND e.session_id = :session_id"
        bound = "AND m.id < :older_than" if older_than_id else ""
    params: dict[str, Any] = {
        "session_id": session_id, "tenant_id": tenant_id, "user_id": user_id,
        "q": vector, "limit": limit,
    }
    if older_than_id:
        params["older_than"] = int(older_than_id)
    with get_sync_session() as db:
        rows = db.execute(text(f"""
            SELECT m.id, m.role, m.content, m.created_at, e.session_id,
                   1.0 - (e.embedding <=> CAST(:q AS vector)) AS score
            FROM chat_message_embeddings AS e
            JOIN chat_messages AS m ON m.id = e.message_id
            WHERE {scope}
              {bound}
            ORDER BY e.embedding <=> CAST(:q AS vector)
            LIMIT :limit
        """), params).mappings().all()
    return [dict(row) for row in rows]


def rank_hits(
    rows: list[dict[str, Any]], *, top_k: int, min_similarity: float, exclude_ids: set[int] | None = None,
    current_session_id: str | None = None,
) -> list[dict[str, Any]]:
    """Filter, decode, de-duplicate and cap raw similarity rows (pure; testable).

    With ``current_session_id`` set, rows from other chats are flagged ``other_chat``.
    """
    exclude = exclude_ids or set()
    seen: set[str] = set()
    hits: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: float(r.get("score") or 0.0), reverse=True):
        try:
            score = float(row.get("score") or 0.0)
            mid = int(row["id"])
        except (TypeError, ValueError, KeyError):
            continue
        if score < min_similarity or mid in exclude:
            continue
        decoded = decode_message(str(row.get("content") or ""), role=str(row.get("role") or "user"))
        if decoded is None or str(decoded.get("type") or "text") != "text":
            continue
        body = " ".join(str(decoded.get("content") or "").split())
        key = body[:200].lower()
        if len(body) < _MIN_INDEX_CHARS or key in seen:
            continue
        seen.add(key)
        created = row.get("created_at")
        hit = {
            "id": mid, "role": str(decoded.get("role") or row.get("role") or "user"),
            "content": body[:_RETRIEVED_CONTENT_CHARS], "score": round(score, 3),
            "created_at": created.isoformat() if hasattr(created, "isoformat") else str(created or ""),
        }
        row_session = str(row.get("session_id") or "")
        if current_session_id and row_session and row_session != str(current_session_id):
            hit["other_chat"] = True
        hits.append(hit)
        if len(hits) >= top_k:
            break
    return hits


async def query_embedding(tenant_id: str, user_id: str, query: str) -> list[float] | None:
    if not query or is_embedding_circuit_open():
        return None
    try:
        vectors = await asyncio.wait_for(
            embed_texts([query[:_EMBED_CHARS]], purpose="query", tenant_id=tenant_id, user_id=user_id),
            timeout=float(settings.CONTEXT_RETRIEVAL_TIMEOUT_SECONDS),
        )
        return vectors[0] if vectors and len(vectors[0]) == _DIM else None
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("message_query_embedding_fallback error_type=%s", type(exc).__name__)
        return None


async def retrieve_relevant_messages(
    tenant_id: str, user_id: str, session_id: str, query: str, *,
    older_than_id: int | None = None, exclude_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Older turns most relevant to ``query`` (fail-open).

    This conversation by default; also the user's other chats when
    ``CONTEXT_RETRIEVAL_CROSS_SESSION`` is enabled.
    """
    if not (settings.MESSAGE_INDEX_ENABLED and settings.CONTEXT_RETRIEVAL_ENABLED):
        return []
    if not (tenant_id and user_id and session_id and str(query or "").strip()) or user_id == "_legacy":
        return []
    try:
        if not await asyncio.to_thread(_enabled_sync, tenant_id, user_id):
            return []
        vector = _vector_literal(await query_embedding(tenant_id, user_id, str(query)))
        if not vector:
            return []
        top_k = int(settings.CONTEXT_RETRIEVAL_TOP_K)
        cross_session = bool(settings.CONTEXT_RETRIEVAL_CROSS_SESSION)
        rows = await asyncio.wait_for(
            asyncio.to_thread(
                _search_sync, session_id, tenant_id, user_id, vector, older_than_id, top_k * 3, cross_session,
            ),
            timeout=float(settings.CONTEXT_RETRIEVAL_TIMEOUT_SECONDS) + 1.0,
        )
        return rank_hits(
            rows, top_k=top_k, min_similarity=float(settings.CONTEXT_RETRIEVAL_MIN_SIMILARITY),
            exclude_ids=exclude_ids, current_session_id=session_id if cross_session else None,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("message_retrieval_failed error_type=%s", type(exc).__name__)
        return []
