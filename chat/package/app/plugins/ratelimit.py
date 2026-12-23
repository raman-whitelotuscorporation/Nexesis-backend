"""
Rate Limiter — Nexesis

Sliding-window rate limiting per (user_id, plugin_name, tool_name).
Uses Redis INCR + EXPIRE for an approximate sliding window.

Key format:  rl:{tenant_id}:{user_id}:{plugin_name}:{tool_name}
Window:      60 seconds (1 minute)
Default:     20 requests / minute per tool
Write tools: configurable lower limit via ToolDefinition.rate_limit

Graceful degradation: if Redis is unavailable, all calls are allowed
(fail-open) and a warning is logged. Rate limiting must never break
the core chat flow.
"""
from __future__ import annotations
import logging
from urllib.parse import quote
from package.app.settings import settings

logger = logging.getLogger(__name__)

_WINDOW_SECONDS = 60


def rate_limit_key(tenant_id: str, user_id: str, plugin_name: str, tool_name: str) -> str:
    """Return a stable rate-limit key scoped to the authenticated tenant and user."""
    components = (tenant_id or "default", user_id or "", plugin_name or "", tool_name or "")
    encoded = [quote(str(value), safe="-_.~") for value in components]
    return "rl:" + ":".join(encoded)


def _get_redis():
    """Always return a fresh client; import the optional client only on use."""
    import redis.asyncio as aioredis
    return aioredis.from_url(
        settings.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
        retry_on_timeout=True,
        health_check_interval=30,
    )


class RateLimiter:
    """
    Per-user, per-tool sliding window rate limiter.

    Usage:
        await rate_limiter.check(user_id, plugin_name, tool_name, limit=20)
        # raises PermissionError if limit exceeded
    """

    async def check(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        limit: int = 20,
        tenant_id: str = "default",
        is_write: bool = False,
    ) -> None:
        """
        Increment the counter for this (user, plugin, tool) window.
        Raises PermissionError if the limit is exceeded.
        Reads fail open if Redis is unavailable. Writes fail closed by default.
        """
        if not settings.RATE_LIMIT_ENABLED:
            return

        key = rate_limit_key(tenant_id, user_id, plugin_name, tool_name)
        client = None
        try:
            client = _get_redis()
            # INCR and EXPIRE must be one atomic operation; also repair legacy
            # keys that exist without a TTL. Redis will never observe a new key
            # between these two commands without an expiry.
            script = """
            local ttl = redis.call('TTL', KEYS[1])
            local count = redis.call('INCR', KEYS[1])
            if count == 1 or ttl == -1 then
                redis.call('EXPIRE', KEYS[1], ARGV[1])
            end
            return {count, redis.call('TTL', KEYS[1])}
            """
            result = await client.eval(script, 1, key, _WINDOW_SECONDS)
            count = int(result[0])
            ttl = int(result[1])
            if ttl < 0:
                raise RuntimeError("rate-limit counter TTL could not be established")
            if count > limit:
                logger.warning(
                    "rate_limit_exceeded user=%s plugin=%s tool=%s count=%d limit=%d",
                    user_id, plugin_name, tool_name, count, limit,
                )
                raise PermissionError(
                    f"Rate limit exceeded for **{tool_name}** "
                    f"({limit} requests/minute). Please wait a moment and try again."
                )
        except PermissionError:
            raise
        except Exception as e:
            # Never expose Redis errors. Read calls fail open; writes are denied
            # when the configured safety policy requires it.
            logger.warning(
                "rate_limiter Redis unavailable user=%s tool=%s error_type=%s",
                user_id, tool_name, type(e).__name__,
            )
            if is_write and settings.RATE_LIMIT_FAIL_CLOSED_WRITES:
                raise PermissionError(
                    "Write action blocked because rate limiting is temporarily unavailable."
                ) from None
        finally:
            if client is not None:
                close = getattr(client, "aclose", None)
                if close:
                    try:
                        await close()
                    except Exception:
                        logger.debug("rate_limiter Redis client close failed", exc_info=True)

    async def get_remaining(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        limit: int = 20,
        tenant_id: str = "default",
    ) -> int:
        """Return remaining calls in the current tenant/user window."""
        key = rate_limit_key(tenant_id, user_id, plugin_name, tool_name)
        client = None
        try:
            client = _get_redis()
            val = await client.get(key)
            used = int(val) if val else 0
            return max(0, limit - used)
        except Exception:
            return limit
        finally:
            if client is not None:
                close = getattr(client, "aclose", None)
                if close:
                    try:
                        await close()
                    except Exception:
                        logger.debug("rate_limiter Redis client close failed", exc_info=True)


# Singleton
rate_limiter = RateLimiter()
