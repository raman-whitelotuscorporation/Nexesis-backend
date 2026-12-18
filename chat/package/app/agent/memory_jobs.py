"""Durable post-turn work using the existing PostgreSQL database.

A few lightweight workers per chat-service process drain the queue: SKIP LOCKED and
leases make it safe with multiple workers and API processes and recover abandoned jobs,
and a per-session guard keeps two workers from processing the same conversation at once
(its jobs run in order, so cursors and summaries never race).
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text

from package.app.db import get_sync_session
from package.app.settings import settings
from sharedlib.db.models import MemoryProcessingJob

logger = logging.getLogger(__name__)


class MemoryProcessingDeferred(RuntimeError):
    def __init__(self, retry_after_seconds: float, reason: str = "memory_processing_deferred") -> None:
        self.retry_after_seconds = max(1.0, min(3600.0, float(retry_after_seconds)))
        super().__init__(reason)


def _cleanup_terminal_jobs_sync(batch_size: int = 100) -> int:
    """Delete a bounded batch of completed/dead jobs older than 30 days."""
    with get_sync_session() as db:
        result = db.execute(text("""
            WITH expired AS (
                SELECT id FROM memory_processing_jobs
                WHERE status IN ('completed', 'failed')
                  AND completed_at < NOW() - INTERVAL '30 days'
                ORDER BY completed_at ASC
                LIMIT :batch_size
            )
            DELETE FROM memory_processing_jobs AS job
            USING expired
            WHERE job.id = expired.id
        """), {"batch_size": max(1, min(500, int(batch_size)))})
        deleted = int(result.rowcount or 0)
        if deleted:
            db.commit()
        return deleted


def _claim_job_sync(lease_seconds: int) -> dict[str, Any] | None:
    with get_sync_session() as db:
        row = db.execute(text("""
            WITH candidate AS (
                SELECT j.id
                FROM memory_processing_jobs AS j
                WHERE ((j.status = 'queued' AND j.available_at <= NOW())
                    OR (j.status = 'running' AND j.locked_at < NOW() - (:lease_seconds * INTERVAL '1 second')))
                  -- one conversation at a time: skip a session that another worker is processing...
                  AND NOT EXISTS (
                      SELECT 1 FROM memory_processing_jobs AS r
                      WHERE r.session_id = j.session_id AND r.id <> j.id AND r.status = 'running'
                        AND r.locked_at >= NOW() - (:lease_seconds * INTERVAL '1 second')
                  )
                  -- ...and close the window where two workers claim the same session at the same instant
                  AND pg_try_advisory_xact_lock(hashtext(j.session_id))
                ORDER BY j.available_at ASC, j.id ASC
                LIMIT 1
                FOR UPDATE OF j SKIP LOCKED
            )
            UPDATE memory_processing_jobs AS job
               SET status = 'running',
                   attempts = job.attempts + 1,
                   locked_at = NOW(),
                   updated_at = NOW()
              FROM candidate
             WHERE job.id = candidate.id
            RETURNING job.id, job.session_id, job.tenant_id, job.user_id,
                      job.turn_key, job.payload, job.attempts
        """), {"lease_seconds": max(30, int(lease_seconds))}).mappings().first()
        if not row:
            return None
        db.commit()
        return dict(row)


def _finish_job_sync(job_id: int, attempts: int, error: str | None, retry_after_seconds: float | None = None) -> None:
    now = datetime.now(timezone.utc)
    with get_sync_session() as db:
        if error is None:
            db.execute(text("""
                UPDATE memory_processing_jobs
                   SET status = 'completed', locked_at = NULL,
                       completed_at = :now, last_error = NULL, updated_at = :now,
                       payload = (COALESCE(payload::jsonb, '{}'::jsonb) - 'user_message')::json
                 WHERE id = :job_id AND status = 'running'
            """), {"now": now, "job_id": int(job_id)})
        else:
            max_attempts = max(1, int(settings.MEMORY_JOB_MAX_ATTEMPTS))
            terminal = int(attempts) >= max_attempts
            delay = min(300, 2 ** min(8, max(1, int(attempts))))
            if retry_after_seconds is not None:
                delay = max(delay, min(3600, max(1, int(retry_after_seconds))))
            db.execute(text("""
                UPDATE memory_processing_jobs
                   SET status = :status,
                       available_at = CASE WHEN :terminal THEN available_at
                                            ELSE :now + (:delay * INTERVAL '1 second') END,
                       locked_at = NULL,
                       last_error = :last_error,
                       updated_at = :now,
                       completed_at = CASE WHEN :terminal THEN :now ELSE NULL END,
                       payload = CASE WHEN :terminal
                                      THEN (COALESCE(payload::jsonb, '{}'::jsonb) - 'user_message')::json
                                      ELSE payload END
                 WHERE id = :job_id AND status = 'running'
            """), {
                "status": "failed" if terminal else "queued",
                "terminal": terminal, "now": now, "delay": delay,
                "last_error": str(error)[:500], "job_id": int(job_id),
            })
        db.commit()


# NOTE: ``payload.user_message`` (a 200-character snippet used only to label an episode) is
# removed as soon as a job reaches a final state, so completed rows never keep user text.


async def _process_job(job: dict[str, Any]) -> None:
    payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
    tenant_id = str(job.get("tenant_id") or "")
    user_id = str(job.get("user_id") or "")
    session_id = str(job.get("session_id") or "")
    turn_reference = {
        "turn_key": str(job.get("turn_key") or ""),
        "turn_failed": bool(payload.get("turn_failed")),
        "turn_completed": bool(payload.get("turn_completed")),
        "user_message": str(payload.get("user_message") or "")[:200],
    }
    if turn_reference["turn_completed"] and not turn_reference["turn_failed"] and settings.MEMORY_EPISODE_WRITE_ENABLED:
        from package.app.agent.episodic_memory import consolidate_turn_memory
        completed = await consolidate_turn_memory(tenant_id, user_id, session_id, turn_reference, strict=True)
        if not completed:
            raise RuntimeError("episodic_memory_not_completed")
    from package.app.agent.conversation_summary import summarize_session_after_response
    summary_result = await summarize_session_after_response(session_id, tenant_id, user_id)
    if isinstance(summary_result, (int, float)) and not isinstance(summary_result, bool) and summary_result > 0:
        raise MemoryProcessingDeferred(summary_result)
    if summary_result is False:
        raise MemoryProcessingDeferred(30.0, "conversation_summary_not_persisted")
    # Embedding index is useful but optional; run it after durable facts/summaries
    # so a temporarily unavailable embedding provider cannot block those writes.
    from package.app.agent.message_index import index_session_messages
    await index_session_messages(session_id, tenant_id, user_id, strict=True)


async def run_memory_processing_worker(stop_event: asyncio.Event, worker_id: int = 0) -> None:
    """Poll one job at a time per worker; no separate broker or unbounded task fan-out."""
    poll_seconds = max(1, int(settings.MEMORY_JOB_POLL_SECONDS))
    lease_seconds = max(30, int(settings.MEMORY_JOB_LEASE_SECONDS))
    logger.info("memory_processing_worker_started worker=%d poll_seconds=%d", worker_id, poll_seconds)
    last_cleanup = 0.0
    while not stop_event.is_set():
        try:
            if worker_id == 0 and time.monotonic() - last_cleanup >= 86400:
                await asyncio.to_thread(_cleanup_terminal_jobs_sync)
                last_cleanup = time.monotonic()
            job = await asyncio.to_thread(_claim_job_sync, lease_seconds)
            if job is None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_seconds)
                except asyncio.TimeoutError:
                    pass
                continue
            try:
                await _process_job(job)
                await asyncio.to_thread(_finish_job_sync, int(job["id"]), int(job.get("attempts") or 1), None)
            except asyncio.CancelledError:
                # Leave the lease in place. Another process reclaims it after expiry.
                raise
            except Exception as exc:
                logger.warning("memory_processing_job_failed job_id=%s error_type=%s", job.get("id"), type(exc).__name__)
                retry_after = exc.retry_after_seconds if isinstance(exc, MemoryProcessingDeferred) else None
                await asyncio.to_thread(
                    _finish_job_sync, int(job["id"]), int(job.get("attempts") or 1),
                    type(exc).__name__, retry_after,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("memory_processing_worker_loop_failed error_type=%s", type(exc).__name__)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_seconds)
            except asyncio.TimeoutError:
                pass
    logger.info("memory_processing_worker_stopped worker=%d", worker_id)
