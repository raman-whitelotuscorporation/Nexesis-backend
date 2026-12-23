"""Row-Level Security tenant context.

When DB_RLS_ENABLED=true and a tenant is in context, each transaction switches to
the restricted role ``wl_app`` and publishes ``app.tenant_id``, so the policies in
ops/rls.sql apply. Without a tenant (login, migrations, background workers)
nothing changes. This guards against a missing tenant filter in application code.
It does NOT contain SQL injection, which could RESET ROLE.
"""
from __future__ import annotations

import contextvars
import os
from contextlib import contextmanager

from sqlalchemy import event, text
from sqlalchemy.orm import Session

ENABLED = os.getenv("DB_RLS_ENABLED", "false").strip().lower() == "true"

_MISSING_ROLE_HELP = (
    "DB_RLS_ENABLED=true but the Postgres role 'wl_app' does not exist. "
    "Apply ops/rls.sql to this database (dev: ./ops/apply_rls_dev.sh), "
    "or set DB_RLS_ENABLED=false. Re-run it after new migrations."
)


def _is_missing_role(exc: BaseException) -> bool:
    text_ = str(exc)
    return "wl_app" in text_ and "does not exist" in text_
_tenant: contextvars.ContextVar[str | None] = contextvars.ContextVar("wl_tenant", default=None)


def set_tenant(tenant_id: str | None) -> contextvars.Token:
    return _tenant.set(str(tenant_id).strip() or None if tenant_id else None)


@contextmanager
def tenant_scope(tenant_id: str | None):
    token = set_tenant(tenant_id)
    try:
        yield
    finally:
        _tenant.reset(token)


@event.listens_for(Session, "after_begin")
def _apply_tenant(session, transaction, connection) -> None:
    tenant = _tenant.get()
    if ENABLED and tenant and connection.dialect.name == "postgresql":
        try:
            connection.execute(text("SET LOCAL ROLE wl_app"))
        except Exception as exc:
            if _is_missing_role(exc):
                raise RuntimeError(_MISSING_ROLE_HELP) from exc
            raise
        connection.execute(text("SELECT set_config('app.tenant_id', :t, true)"), {"t": tenant})


async def scope_asyncpg(conn) -> None:
    """asyncpg pool ``setup`` hook. RESET ALL does not reset the role, so always set it."""
    if not ENABLED:
        return
    tenant = _tenant.get()
    if tenant:
        try:
            await conn.execute("SET ROLE wl_app")
        except Exception as exc:
            if _is_missing_role(exc):
                raise RuntimeError(_MISSING_ROLE_HELP) from exc
            raise
        await conn.execute("SELECT set_config('app.tenant_id', $1, false)", tenant)
    else:
        await conn.execute("RESET ROLE")


class TenantMiddleware:
    """Pure ASGI middleware: takes the tenant from the gateway's x-tenant-id header."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        tenant = dict(scope["headers"]).get(b"x-tenant-id", b"").decode("latin-1")
        with tenant_scope(tenant):
            await self.app(scope, receive, send)
