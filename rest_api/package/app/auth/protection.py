"""Abuse protection for the public auth routes: rate limits, lockout and CAPTCHA.

Independent of RATE_LIMITER_ENABLED (the chat limiter). If Redis fails, the
limits fall back to per-process memory instead of switching off.
"""
from __future__ import annotations

import hashlib
import logging
import time

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse

from package.app.cache.base import get_redis
from package.app.settings import settings

logger = logging.getLogger(__name__)

_SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
_MEMORY_MAX_KEYS = 10_000
_memory: dict[str, tuple[int, float]] = {}  # key -> (count, expires_at)


def client_ip(request: Request) -> str:
    """nginx overwrites X-Real-IP. X-Forwarded-For is client-controlled, so ignore it."""
    real_ip = request.headers.get("x-real-ip", "").strip()
    return real_ip or (request.client.host if request.client else "unknown")


def _memory_hit(key: str, window: int) -> tuple[int, int]:
    now = time.monotonic()
    if len(_memory) >= _MEMORY_MAX_KEYS:
        for stale in [k for k, (_, exp) in _memory.items() if exp <= now]:
            del _memory[stale]
        while len(_memory) >= _MEMORY_MAX_KEYS:
            del _memory[next(iter(_memory))]
    count, expires = _memory.get(key, (0, now + window))
    if expires <= now:
        count, expires = 0, now + window
    _memory[key] = (count + 1, expires)
    return count + 1, int(expires - now) + 1


async def _hit(key: str, window: int) -> tuple[int, int]:
    """Atomically count one event. Returns (count, seconds until reset)."""
    try:
        pipe = get_redis().pipeline(transaction=True)
        pipe.set(key, 0, ex=window, nx=True)
        pipe.incr(key)
        pipe.ttl(key)
        _, count, ttl = await pipe.execute()
        return int(count), max(int(ttl), 1)
    except Exception as exc:
        logger.error("auth_protection_redis_unavailable error_type=%s", type(exc).__name__)
        return _memory_hit(key, window)


def _too_many(retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"message": "Too many attempts. Please try again later."},
        headers={"Retry-After": str(retry_after)},
    )


async def check_ip_limit(request: Request, action: str, limit: int, window: int) -> JSONResponse | None:
    if not settings.AUTH_PROTECTION_ENABLED:
        return None
    ip = client_ip(request)
    count, retry_after = await _hit(f"auth:ip:{action}:{ip}", window)
    if count > limit:
        logger.warning("auth_rate_limited action=%s ip=%s", action, ip)
        return _too_many(retry_after)
    return None


def _lock_keys(request: Request, email: str) -> tuple[str, str]:
    account = hashlib.sha256(email.strip().lower().encode()).hexdigest()
    return f"auth:fail:{account}:{client_ip(request)}", f"auth:fail:{account}"


async def reserve_login_attempt(request: Request, email: str) -> JSONResponse | None:
    """Count the attempt BEFORE checking the password, so parallel guesses can't slip past.

    Unknown emails are counted too, so lockout does not reveal which accounts exist.
    """
    if not settings.AUTH_PROTECTION_ENABLED:
        return None
    pair_key, account_key = _lock_keys(request, email)
    window = settings.LOCKOUT_WINDOW_SECONDS
    # Per (account, IP) first: one blocked source stops adding to the account total.
    for key, limit in (
        (pair_key, settings.LOCKOUT_MAX_PER_IP),
        (account_key, settings.LOCKOUT_MAX_PER_ACCOUNT),
    ):
        count, retry_after = await _hit(key, window)
        if count > limit:
            logger.warning("auth_locked_out account=%s ip=%s", account_key[-64:][:12], client_ip(request))
            return _too_many(retry_after)
    return None


async def release_login_attempt(request: Request, email: str, succeeded: bool) -> None:
    """Success clears this IP's counter. A backend error only refunds the one attempt."""
    if not settings.AUTH_PROTECTION_ENABLED:
        return
    pair_key, account_key = _lock_keys(request, email)
    refund = [account_key] if succeeded else [account_key, pair_key]
    try:
        redis = get_redis()
        if succeeded:
            await redis.delete(pair_key)
        for key in refund:
            if await redis.exists(key):
                await redis.decr(key)
    except Exception as exc:
        logger.error("auth_protection_redis_unavailable error_type=%s", type(exc).__name__)
    if succeeded:
        _memory.pop(pair_key, None)
    for key in refund:
        if key in _memory:
            count, expires = _memory[key]
            _memory[key] = (max(count - 1, 0), expires)


async def check_captcha(request: Request, token: str | None) -> JSONResponse | None:
    """Verify a Turnstile token. Off when no secret is set; fails closed otherwise."""
    if not settings.TURNSTILE_SECRET_KEY:
        return None
    failed = JSONResponse(
        status_code=400, content={"message": "Please complete the security check and try again."}
    )
    if not token:
        return failed
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                _SITEVERIFY_URL,
                data={
                    "secret": settings.TURNSTILE_SECRET_KEY,
                    "response": token,
                    "remoteip": client_ip(request),
                },
            )
            resp.raise_for_status()
            success = resp.json().get("success") is True
    except (httpx.HTTPError, ValueError) as exc:
        logger.error("captcha_verify_unavailable error_type=%s", type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"message": "Security check is temporarily unavailable. Please try again."},
        )
    return None if success else failed
