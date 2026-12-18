"""
chat/handlers/_helpers.py
Shared synchronous DB helpers used by BaseHandler.process().
"""
from __future__ import annotations
import logging
import hmac
from datetime import datetime, timezone

from sqlalchemy import select, desc
from sqlalchemy.orm import Session

from sharedlib.db.models import ChatSession, ChatMessage, MemoryProcessingJob
from sharedlib.chat.messages import decode_message, encode_message
from package.app.settings import settings
from package.app.db import get_sync_session

logger = logging.getLogger(__name__)


def is_trusted_internal_request(provided_secret: str) -> bool:
    """Validate the shared secret used by the REST gateway for internal calls."""
    expected = str(settings.INTERNAL_SECRET or "")
    if not expected:
        return False
    return hmac.compare_digest(
        str(provided_secret or "").encode("utf-8"),
        expected.encode("utf-8"),
    )


# ── Sync (used by BaseHandler.process) ───────────────────────────────────────

def ensure_session_sync(
    session_id: str,
    db: Session,
    user_id: str = "",
    tenant_id: str = "default",
) -> None:
    tenant_id = (tenant_id or "default")[:64]
    existing = db.execute(
        select(ChatSession).where(
            ChatSession.session_id == session_id,
            ChatSession.tenant_id == tenant_id,
        )
    ).scalars().first()
    if not existing:
        # A globally existing session in another tenant is not adopted/reassigned.
        conflict = db.execute(
            select(ChatSession.session_id).where(ChatSession.session_id == session_id)
        ).first()
        if conflict:
            return
        db.add(ChatSession(session_id=session_id, user_id=user_id or None, tenant_id=tenant_id))
        db.commit()
        logger.info("Auto-created session for user=%s", user_id)
    elif user_id and not existing.user_id:
        # Fail closed: an ownerless legacy session must be claimed only by an
        # explicit creation flow, not by a chat request.
        return


def load_history_sync(
    session_id: str, db: Session, *, user_id: str = "", tenant_id: str = "default",
) -> list[dict]:
    """Newest ``HISTORY_LOAD_MESSAGES`` messages, oldest first.

    The context builder (agent/context_budget.py) decides how many of these fit
    the token budget; the loader only bounds database work. Each entry carries its
    message ``id`` so retrieval can exclude what the window already shows.
    """
    if not session_id or not user_id:
        return []
    rows = db.execute(
        select(ChatMessage)
        .join(ChatSession, ChatSession.session_id == ChatMessage.session_id)
        .where(
            ChatMessage.session_id == session_id,
            ChatSession.tenant_id == (tenant_id or "default")[:64],
            ChatSession.user_id == user_id,
        )
        .order_by(desc(ChatMessage.id))
        .limit(settings.HISTORY_LOAD_MESSAGES)
    ).scalars().all()
    history: list[dict] = []
    for message in reversed(rows):
        decoded = decode_message(message.content, role=message.role)
        if decoded is None:
            continue
        # LangGraph only needs conversational text. Structured UI state is
        # persisted for history rendering but must not leak transport markers
        # into the model context.
        history.append({
            "id": message.id,
            "role": decoded["role"],
            "content": decoded.get("content", ""),
            "type": decoded.get("type", "text"),
            "data": decoded.get("data", {}),
        })
    return history


def save_message_sync(
    session_id: str,
    *,
    role: str,
    content: str = "",
    message_type: str = "text",
    data: dict | None = None,
    user_id: str = "",
    tenant_id: str = "default",
    post_turn_job: dict | None = None,
) -> bool:
    if not session_id or not user_id:
        logger.warning("message_save_skipped: missing authenticated scope")
        return False
    with get_sync_session() as db:
        session = db.execute(
            select(ChatSession).where(
                ChatSession.session_id == session_id,
                ChatSession.tenant_id == (tenant_id or "default")[:64],
                ChatSession.user_id == user_id,
            )
        ).scalars().first()
        if not session:
            logger.warning("message_save_skipped: session scope mismatch")
            return False
        db.add(ChatMessage(
            session_id=session_id,
            role=role,
            content=encode_message(content, message_type=message_type, data=data),
        ))
        # Persist the post-turn memory job in the SAME transaction as the
        # assistant message. This removes the process-death gap between the
        # response commit and a separate queue-enqueue call.
        if role == "assistant" and isinstance(post_turn_job, dict):
            turn_key = str(post_turn_job.get("turn_key") or "").strip()[:64]
            if turn_key:
                from sqlalchemy.dialects.postgresql import insert
                now = datetime.now(timezone.utc)
                payload = {
                    "turn_key": turn_key,
                    "turn_failed": bool(post_turn_job.get("turn_failed")),
                    "turn_completed": bool(post_turn_job.get("turn_completed")),
                    "user_message": str(post_turn_job.get("user_message") or "")[:200],
                }
                db.execute(insert(MemoryProcessingJob).values(
                    session_id=session_id,
                    tenant_id=(tenant_id or "default")[:64],
                    user_id=user_id[:64],
                    turn_key=turn_key,
                    payload=payload,
                    status="queued",
                    attempts=0,
                    available_at=now,
                    created_at=now,
                    updated_at=now,
                ).on_conflict_do_nothing(constraint="uq_memory_processing_job_turn"))
        session.updated_at = datetime.now(timezone.utc)
        db.add(session)
        db.commit()
    return True


def save_user_message_sync(
    session_id: str,
    content: str,
    *,
    message_type: str = "text",
    data: dict | None = None,
    user_id: str = "",
    tenant_id: str = "default",
) -> None:
    save_message_sync(
        session_id,
        role="user",
        content=content,
        message_type=message_type,
        data=data,
        user_id=user_id,
        tenant_id=tenant_id,
    )


def save_assistant_message_sync(
    session_id: str,
    content: str,
    *,
    message_type: str = "text",
    data: dict | None = None,
    user_id: str = "",
    tenant_id: str = "default",
    post_turn_job: dict | None = None,
) -> bool:
    return save_message_sync(
        session_id,
        role="assistant",
        content=content,
        message_type=message_type,
        data=data,
        user_id=user_id,
        tenant_id=tenant_id,
        post_turn_job=post_turn_job,
    )
