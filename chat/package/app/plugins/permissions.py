"""
Plugin Permissions — Nexesis

The LLM should NEVER be the security boundary.
Every tool call goes through this layer first.

Architecture (from ChatGPT answer §11):
  LLM
   ↓
  Tool request
   ↓
  Authorization Service  ← this file
   ↓
  Check: user identity, plugin enabled, account connected,
         permission, action allowed, confirmation required
   ↓
  ALLOW / DENY
   ↓
  External API

Per-user permission model (§12):
  User A:
    email: search ✓, read ✓, draft ✓, send ✗
    jira: read ✓, create_issue ✗

Database tables (§20):
  plugin_permissions(user_id, plugin_name, tool_name, result)
  plugin_connections(user_id, plugin_name, status)

Fail-closed: DB unavailability → DENY
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from enum import Enum

from sqlalchemy import select, delete
from sqlalchemy.dialects.postgresql import insert as pg_insert

from sharedlib.db.models import PluginPermission, User
from sharedlib.tenant_scope import normalize_tenant_id, tenant_matches
from sharedlib.exception import DataUnavailableError

logger = logging.getLogger(__name__)


class PermissionResult(str, Enum):
    ALLOW                 = "allow"
    DENY                  = "deny"
    REQUIRES_CONFIRMATION = "requires_confirmation"
    NOT_CONNECTED         = "not_connected"


@dataclass
class PermissionCheck:
    result:  PermissionResult
    reason:  str = ""
    plugin:  str = ""
    action:  str = ""
    user_id: str = ""


# Default policy per tool category. Mutations are exposed only as
# approval-required capabilities; the central dispatcher still verifies the
# exact scoped action ID and immutable payload before any provider call.
# Unknown categories remain fail-closed.
_CATEGORY_DEFAULTS: dict[str, PermissionResult] = {
    "READ":        PermissionResult.ALLOW,
    "WRITE":       PermissionResult.REQUIRES_CONFIRMATION,
    "DESTRUCTIVE": PermissionResult.REQUIRES_CONFIRMATION,
    "UTILITY":     PermissionResult.ALLOW,
}


class PluginPermissions:
    """
    DB-backed permission store with fail-closed behavior.

    Rows in plugin_permissions only exist for user-specific overrides.
    When no row exists, the category default policy applies.

    Fail-closed: Any DB error results in DENY to prevent unauthorized access.
    """

    async def check(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        tool_category: str,
        plugin_connected: bool,
        tenant_id: str | None = None,
    ) -> PermissionCheck:
        """
        Check whether user_id is allowed to call tool_name on plugin_name.
        Returns PermissionCheck with result and reason.
        
        Fail-closed behavior:
        - Plugin not connected → NOT_CONNECTED
        - DB error → DENY
        - Unknown category → DENY
        """
        # 1. Plugin must be connected
        if not plugin_connected and plugin_name:
            return PermissionCheck(
                result=PermissionResult.NOT_CONNECTED,
                reason=f"Plugin '{plugin_name}' is not connected.",
                plugin=plugin_name,
                action=tool_name,
                user_id=user_id,
            )

        # 2. Check DB for user-specific override (fail-closed on error)
        try:
            override = await self._get_override(user_id, plugin_name, tool_name, tenant_id=tenant_id)
            if override is not None:
                return PermissionCheck(
                    result=override,
                    reason=f"User override: {override.value}",
                    plugin=plugin_name,
                    action=tool_name,
                    user_id=user_id,
                )
        except DataUnavailableError:
            # DB unavailable - fail closed
            logger.error(
                "permissions.check: DB unavailable for user=%s plugin=%s tool=%s - DENY",
                user_id, plugin_name, tool_name,
            )
            return PermissionCheck(
                result=PermissionResult.DENY,
                reason="Permission service unavailable - access denied for security",
                plugin=plugin_name,
                action=tool_name,
                user_id=user_id,
            )
        except Exception as e:
            # Any other error - fail closed
            logger.error(
                "permissions.check: unexpected error for user=%s plugin=%s tool=%s err=%s - DENY",
                user_id, plugin_name, tool_name, e,
            )
            return PermissionCheck(
                result=PermissionResult.DENY,
                reason="Permission check failed - access denied for security",
                plugin=plugin_name,
                action=tool_name,
                user_id=user_id,
            )

        # 3. Apply category default (fail-closed for unknown categories)
        default = _CATEGORY_DEFAULTS.get(tool_category, PermissionResult.DENY)
        return PermissionCheck(
            result=default,
            reason=f"Category default ({tool_category}): {default.value}",
            plugin=plugin_name,
            action=tool_name,
            user_id=user_id,
        )

    async def resolve_tool_access(
        self, *, user_id: str, tenant_id: str,
        tools: list[tuple[str, str, str]],
    ) -> dict[str, PermissionResult]:
        """Resolve current access for a live set of capabilities with one scoped DB read.

        Each tuple is (plugin, tool, category). A tenant/DB failure denies the
        complete result. Dispatch always rechecks the individual permission.
        """
        if not user_id or not tenant_id:
            return {}
        try:
            from sharedlib.db.database import AsyncSessionLocal
            async with AsyncSessionLocal() as session:
                effective_tenant = await self._effective_tenant(session, user_id, tenant_id)
                rows = await session.execute(
                    select(
                        PluginPermission.plugin_name,
                        PluginPermission.tool_name,
                        PluginPermission.result,
                    ).where(
                        PluginPermission.tenant_id == effective_tenant,
                        PluginPermission.user_id == user_id,
                    )
                )
                overrides = {
                    (str(plugin), str(tool)): PermissionResult(result)
                    for plugin, tool, result in rows.all()
                }
            return {
                f"{plugin}.{tool}": overrides.get(
                    (plugin, tool),
                    _CATEGORY_DEFAULTS.get(str(category).upper(), PermissionResult.DENY),
                )
                for plugin, tool, category in tools
            }
        except Exception as exc:
            logger.error(
                "permissions.resolve_tool_access failed user=%s error_type=%s; catalog denied",
                user_id, type(exc).__name__,
            )
            return {}

    async def allowed_tool_ids(
        self, *, user_id: str, tenant_id: str,
        tools: list[tuple[str, str, str]],
    ) -> set[str]:
        """Backward-compatible view of capabilities visible to this identity."""
        decisions = await self.resolve_tool_access(
            user_id=user_id, tenant_id=tenant_id, tools=tools,
        )
        return {
            tool_id for tool_id, decision in decisions.items()
            if decision in {PermissionResult.ALLOW, PermissionResult.REQUIRES_CONFIRMATION}
        }

    async def _effective_tenant(self, session, user_id: str, tenant_id: str | None) -> str:
        """Resolve tenant from the canonical user row and reject caller mismatches."""
        result = await session.execute(select(User.tenant_id).where(User.user_id == user_id))
        actual = result.scalar_one_or_none()
        if not actual:
            raise DataUnavailableError(message="Unknown user tenant", source="plugin_permissions")
        actual = normalize_tenant_id(actual)
        if not tenant_matches(tenant_id, actual):
            raise DataUnavailableError(message="User tenant mismatch", source="plugin_permissions")
        return actual

    async def _get_override(
        self, user_id: str, plugin_name: str, tool_name: str, tenant_id: str | None = None,
    ) -> PermissionResult | None:
        """Fetch a tenant+user-specific permission override; fail closed on identity/DB errors."""
        try:
            from sharedlib.db.database import AsyncSessionLocal
            async with AsyncSessionLocal() as session:
                effective_tenant = await self._effective_tenant(session, user_id, tenant_id)
                row = await session.execute(
                    select(PluginPermission.result).where(
                        PluginPermission.tenant_id == effective_tenant,
                        PluginPermission.user_id == user_id,
                        PluginPermission.plugin_name == plugin_name,
                        PluginPermission.tool_name == tool_name,
                    )
                )
                value = row.scalar_one_or_none()
                if value is not None:
                    return PermissionResult(value)
        except DataUnavailableError:
            raise
        except Exception as e:
            logger.warning(
                "permissions._get_override user=%s plugin=%s tool=%s error_type=%s",
                user_id, plugin_name, tool_name, type(e).__name__,
            )
            raise DataUnavailableError(
                message="Permission database unavailable",
                source="plugin_permissions",
            ) from e
        return None

    async def set_permission(
        self,
        user_id: str,
        plugin_name: str,
        tool_name: str,
        result: PermissionResult,
        tenant_id: str | None = None,
    ) -> None:
        """Upsert one tenant-scoped user permission override."""
        try:
            from sharedlib.db.database import AsyncSessionLocal
            async with AsyncSessionLocal() as session:
                effective_tenant = await self._effective_tenant(session, user_id, tenant_id)
                stmt = (
                    pg_insert(PluginPermission)
                    .values(
                        tenant_id=effective_tenant,
                        user_id=user_id,
                        plugin_name=plugin_name,
                        tool_name=tool_name,
                        result=result.value,
                    )
                    .on_conflict_do_update(
                        constraint="uq_plugin_permission_tenant_user_tool",
                        set_={"result": result.value},
                    )
                )
                await session.execute(stmt)
                await session.commit()
            logger.info(
                "permission_set user=%s plugin=%s tool=%s result=%s",
                user_id, plugin_name, tool_name, result.value,
            )
        except Exception as e:
            logger.error(
                "permissions.set_permission user=%s plugin=%s tool=%s error_type=%s",
                user_id, plugin_name, tool_name, type(e).__name__,
            )
            raise DataUnavailableError(
                message="Failed to set permission",
                source="plugin_permissions",
            ) from e

    async def revoke(
        self, user_id: str, plugin_name: str, tool_name: str | None = None,
        tenant_id: str | None = None,
    ) -> None:
        """Delete overrides from the verified tenant only."""
        try:
            from sharedlib.db.database import AsyncSessionLocal
            async with AsyncSessionLocal() as session:
                effective_tenant = await self._effective_tenant(session, user_id, tenant_id)
                q = delete(PluginPermission).where(
                    PluginPermission.tenant_id == effective_tenant,
                    PluginPermission.user_id == user_id,
                    PluginPermission.plugin_name == plugin_name,
                )
                if tool_name:
                    q = q.where(PluginPermission.tool_name == tool_name)
                await session.execute(q)
                await session.commit()
        except Exception as e:
            logger.error(
                "permissions.revoke user=%s plugin=%s tool=%s error_type=%s",
                user_id, plugin_name, tool_name, type(e).__name__,
            )
            raise DataUnavailableError(
                message="Failed to revoke permission",
                source="plugin_permissions",
            ) from e


# Singleton — shared across the application
permissions = PluginPermissions()
