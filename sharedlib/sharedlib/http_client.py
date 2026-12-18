"""Loop-safe shared HTTP clients with per-request timeouts and isolated users.

The pooled clients intentionally carry no caller identity, authentication headers,
or cookies. Supply identity headers on each request. For code running in an
intentionally short-lived event loop, use :func:`use_per_call_clients` so that
its transports are closed with that loop rather than retained in the pool.
"""
from __future__ import annotations

import asyncio
import contextvars
import http.cookiejar
import logging
import os
import threading
import weakref
from contextlib import asynccontextmanager, contextmanager

import httpx

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


_PROVIDER_MAX_CONNECTIONS = _env_int("PROVIDER_HTTP_MAX_CONNECTIONS", 8)
_PROVIDER_MAX_KEEPALIVE = min(
    _PROVIDER_MAX_CONNECTIONS, _env_int("PROVIDER_HTTP_MAX_KEEPALIVE", 4)
)
_INTERNAL_MAX_CONNECTIONS = _env_int("INTERNAL_HTTP_MAX_CONNECTIONS", 8)
_INTERNAL_MAX_KEEPALIVE = min(
    _INTERNAL_MAX_CONNECTIONS, _env_int("INTERNAL_HTTP_MAX_KEEPALIVE", 4)
)


def _disable_cookie_storage(client: httpx.AsyncClient) -> None:
    """Prevent identity-bearing cookies from outliving an individual request."""
    cookie_jar = getattr(getattr(client, "cookies", None), "jar", None)
    if cookie_jar is not None:
        cookie_jar.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))

# chat_stream runs agent work inside asyncio.run() on a single-worker executor.
# Calls reached through that path must not retain transports after that loop ends.
_USE_PER_CALL_CLIENTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "use_per_call_http_clients", default=False
)
# Per-chat-request clients are scoped to one asyncio.run() invocation. They let
# multiple provider calls in one agent turn reuse keep-alive connections without
# retaining an AsyncClient bound to an event loop that will shortly be closed.
_REQUEST_SCOPED_CLIENTS: contextvars.ContextVar[
    tuple[asyncio.AbstractEventLoop, dict[object, httpx.AsyncClient]] | None
] = contextvars.ContextVar("request_scoped_http_clients", default=None)
_DEFAULT_SCOPED_CLIENT_KEY = object()
_DEFAULT_SCOPED_LIMITS = httpx.Limits(
    max_connections=8, max_keepalive_connections=4, keepalive_expiry=4.0
)


def _create_scoped_client(base_url: str = "", limits: httpx.Limits | None = None) -> httpx.AsyncClient:
    client = httpx.AsyncClient(base_url=base_url, limits=limits or _DEFAULT_SCOPED_LIMITS, timeout=None)
    _disable_cookie_storage(client)
    return client


def _request_scoped_client(key: object, base_url: str = "", limits: httpx.Limits | None = None) -> httpx.AsyncClient | None:
    scope = _REQUEST_SCOPED_CLIENTS.get()
    if scope is None:
        return None
    owner_loop, clients = scope
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    # Context variables propagate into child threads. Never reuse an AsyncClient
    # across loops; a child loop will use a per-call client instead.
    if current_loop is not owner_loop:
        return None
    client = clients.get(key)
    if client is None or getattr(client, "is_closed", False):
        client = _create_scoped_client(base_url, limits)
        clients[key] = client
    return client


@asynccontextmanager
async def request_scoped_http_clients():
    """Share HTTP keep-alive connections within one request and close them on exit.

    Nested calls reuse the outer scope. No client escapes the request's event loop,
    which is important for chat requests run with ``asyncio.run`` in a worker thread.
    """
    current_loop = asyncio.get_running_loop()
    existing = _REQUEST_SCOPED_CLIENTS.get()
    if existing is not None and existing[0] is current_loop:
        yield
        return
    clients: dict[object, httpx.AsyncClient] = {}
    token = _REQUEST_SCOPED_CLIENTS.set((current_loop, clients))
    try:
        yield
    finally:
        _REQUEST_SCOPED_CLIENTS.reset(token)
        for client in clients.values():
            try:
                if not client.is_closed:
                    await client.aclose()
            except Exception:
                logger.debug("Request-scoped HTTP client close failed", exc_info=True)


@contextmanager
def use_per_call_clients():
    """Keep HTTP calls in this context on short-lived, per-call clients."""
    token = _USE_PER_CALL_CLIENTS.set(True)
    try:
        yield
    finally:
        _USE_PER_CALL_CLIENTS.reset(token)


class HTTPClientManager:
    """Own one AsyncClient per running event loop, keyed by a weak loop key."""

    def __init__(
        self,
        base_url: str = "",
        max_connections: int = 20,
        max_keepalive: int = 10,
        keepalive_expiry: float = 4.0,
        timeout: float = 30.0,
    ):
        self.base_url = base_url
        # Retained for source compatibility and request-context defaults only;
        # AsyncClient itself is constructed without a default timeout.
        self.timeout = timeout
        self._limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive,
            keepalive_expiry=keepalive_expiry,
        )
        self._clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, httpx.AsyncClient
        ] = weakref.WeakKeyDictionary()
        self._lock = threading.RLock()
        _MANAGERS.add(self)

    async def get_client(self) -> httpx.AsyncClient:
        """Return this loop's client, creating it synchronously on first use."""
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.get(loop)
            if client is None or getattr(client, "is_closed", False):
                client = httpx.AsyncClient(
                    base_url=self.base_url,
                    limits=self._limits,
                    timeout=None,
                    # Follow redirects and TLS verification retain httpx defaults.
                )
                # Never retain a cookie set by one request/user for another.
                _disable_cookie_storage(client)
                self._clients[loop] = client
            return client

    async def close(self) -> None:
        """Close the client bound to the currently running event loop."""
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.pop(loop, None)
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                logger.debug("HTTP client close failed", exc_info=True)

    async def _close_all(self, current_loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            items = list(self._clients.items())
            self._clients.clear()
        for owner_loop, client in items:
            try:
                if getattr(client, "is_closed", False):
                    continue
                if owner_loop is current_loop:
                    await client.aclose()
                elif owner_loop.is_running() and not owner_loop.is_closed():
                    future = asyncio.run_coroutine_threadsafe(client.aclose(), owner_loop)
                    await asyncio.wrap_future(future)
                else:
                    # A completed short-lived loop should have used
                    # use_per_call_clients(). Best-effort cleanup for callers that
                    # created a pooled client from an already-stopped loop.
                    await client.aclose()
            except Exception:
                logger.debug("HTTP client close_all failed", exc_info=True)


_MANAGERS: weakref.WeakSet[HTTPClientManager] = weakref.WeakSet()


class _TimeoutClient:
    """Small facade that places the original per-call timeout on every request."""

    _METHODS = ("get", "options", "head", "post", "put", "patch", "delete", "request")

    def __init__(self, client: httpx.AsyncClient, timeout: float):
        self._client = client
        self._timeout = timeout

    def __getattr__(self, name):
        # Non-request attributes (e.g. base_url) retain the underlying behavior.
        return getattr(self._client, name)

    def _request(self, method_name: str, *args, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return getattr(self._client, method_name)(*args, **kwargs)

    async def get(self, *args, **kwargs):
        return await self._request("get", *args, **kwargs)

    async def options(self, *args, **kwargs):
        return await self._request("options", *args, **kwargs)

    async def head(self, *args, **kwargs):
        return await self._request("head", *args, **kwargs)

    async def post(self, *args, **kwargs):
        return await self._request("post", *args, **kwargs)

    async def put(self, *args, **kwargs):
        return await self._request("put", *args, **kwargs)

    async def patch(self, *args, **kwargs):
        return await self._request("patch", *args, **kwargs)

    async def delete(self, *args, **kwargs):
        return await self._request("delete", *args, **kwargs)

    async def request(self, *args, **kwargs):
        return await self._request("request", *args, **kwargs)


class _PooledRequestContext:
    """Async context manager that does not rewrite exceptions on exit.

    In particular, this preserves frozen dataclass exceptions used by provider
    capability checks; contextlib.asynccontextmanager mutates __traceback__ when
    re-raising them through a generator context manager.
    """

    def __init__(self, manager: HTTPClientManager, timeout: float):
        self._manager = manager
        self._timeout = timeout
        self._client = None
        self._per_call = False

    async def __aenter__(self) -> _TimeoutClient:
        self._per_call = _USE_PER_CALL_CLIENTS.get()
        if self._per_call:
            self._client = _create_scoped_client(self._manager.base_url, self._manager._limits)
        else:
            self._client = _request_scoped_client(
                self._manager, self._manager.base_url, self._manager._limits
            )
            if self._client is None and _REQUEST_SCOPED_CLIENTS.get() is not None:
                # A copied context is being used from a different event loop.
                # Use a locally owned client and close it when this call finishes.
                self._per_call = True
                self._client = _create_scoped_client(self._manager.base_url, self._manager._limits)
            elif self._client is None:
                self._client = await self._manager.get_client()
        return _TimeoutClient(self._client, self._timeout)

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        if self._per_call and self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                logger.debug("Per-call HTTP client close failed", exc_info=True)
        return False


def pooled_request_client(
    manager: HTTPClientManager, timeout: float
) -> _PooledRequestContext:
    """Yield a pooled facade, or a closed-per-call client in short loops.

    The facade passes ``timeout`` to each request rather than setting an
    AsyncClient-wide timeout. Headers and payloads remain request-local.
    """
    return _PooledRequestContext(manager, timeout)


class _ScopedRequestContext:
    """HTTPX-compatible request context that reuses a request-scoped client.

    Outside an explicit request scope this retains the historical per-call
    lifecycle. Inside a scope, repeated calls share connections, but all clients
    are still closed before the request's event loop exits.
    """
    def __init__(self, timeout: float):
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._owns_client = False

    async def __aenter__(self):
        if not _USE_PER_CALL_CLIENTS.get():
            self._client = _request_scoped_client(_DEFAULT_SCOPED_CLIENT_KEY)
        if self._client is not None:
            # Request-level shared clients have no global timeout, so keep the
            # original call site's timeout isolated in the facade.
            return _TimeoutClient(self._client, self._timeout)

        # Outside a request scope preserve the original HTTPX lifecycle and
        # constructor timeout exactly. This also keeps simple test/fake clients
        # and plugin calls outside the chat-stream path fully compatible.
        self._client = httpx.AsyncClient(timeout=self._timeout)
        _disable_cookie_storage(self._client)
        self._owns_client = True
        return self._client

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        if self._owns_client and self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                logger.debug("Scoped HTTP client close failed", exc_info=True)
        return False


def scoped_request_client(timeout: float) -> _ScopedRequestContext:
    """Use request-level connection reuse when available, else a per-call client.

    This helper is intended for chat plugin calls made during agent execution.
    It preserves each call's timeout and request-local headers while reusing TCP/TLS
    connections among sequential calls in the same request.
    """
    return _ScopedRequestContext(timeout)


async def close_all() -> None:
    """Best-effort close of every live manager's loop-bound clients."""
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:  # pragma: no cover - async callers always have a loop
        logger.warning("close_all() called without a running event loop")
        return
    for manager in list(_MANAGERS):
        await manager._close_all(current_loop)


# External provider pools. Google APIs fan out across multiple concurrent pages;
# retain capacity for the pagination/concurrent fetch patterns already in use.
TEAMS_CLIENT = HTTPClientManager(
    base_url="https://graph.microsoft.com/v1.0",
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)
JIRA_CLIENT = HTTPClientManager(
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)
SLACK_CLIENT = HTTPClientManager(
    base_url="https://slack.com/api",
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)
GMAIL_CLIENT = HTTPClientManager(
    base_url="https://www.googleapis.com",
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)
GOOGLE_DRIVE_CLIENT = HTTPClientManager(
    base_url="https://www.googleapis.com",
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)
GOOGLE_CAL_CLIENT = HTTPClientManager(
    base_url="https://www.googleapis.com",
    max_connections=_PROVIDER_MAX_CONNECTIONS,
    max_keepalive=_PROVIDER_MAX_KEEPALIVE,
    keepalive_expiry=15.0,
    timeout=15.0,
)

# Internal service hops use Uvicorn's 5-second default keep-alive timeout.
# Expiry is kept below it so stale idle sockets are retired first.
INTEGRATIONS_CLIENT = HTTPClientManager(
    max_connections=_INTERNAL_MAX_CONNECTIONS,
    max_keepalive=_INTERNAL_MAX_KEEPALIVE,
    keepalive_expiry=4.0, timeout=15.0
)
CHAT_CLIENT = HTTPClientManager(
    max_connections=_INTERNAL_MAX_CONNECTIONS,
    max_keepalive=_INTERNAL_MAX_KEEPALIVE,
    keepalive_expiry=4.0, timeout=15.0
)
INTERNAL_CLIENT = HTTPClientManager(
    max_connections=_INTERNAL_MAX_CONNECTIONS,
    max_keepalive=_INTERNAL_MAX_KEEPALIVE,
    keepalive_expiry=4.0, timeout=15.0
)
