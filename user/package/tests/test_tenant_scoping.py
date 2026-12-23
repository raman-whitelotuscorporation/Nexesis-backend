"""Real SQLAlchemy SQLite tests for tenant-scoped administrative user access."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import sys
import types

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker


@compiles(ARRAY, "sqlite")
def _array_as_json_on_sqlite(element, compiler, **kw):  # test-only: PostgreSQL ARRAY -> JSON text
    return "JSON"

# The handlers receive their session through this module. The local development
# environment may not have the PostgreSQL driver installed; tests replace only
# the session factory with a real SQLite session, never the handler/queries.
if importlib.util.find_spec("psycopg2") is None:
    db_stub = types.ModuleType("package.app.db")
    db_stub.get_sync_session = lambda: None
    sys.modules.setdefault("package.app.db", db_stub)
if importlib.util.find_spec("bcrypt") is None:
    security_stub = types.ModuleType("package.app.security")
    security_stub.hash_password = lambda value: str(value)
    security_stub.verify_password = lambda raw, hashed: str(raw) == str(hashed)
    sys.modules.setdefault("package.app.security", security_stub)

from sharedlib.db.models import Organization, OrganizationMembership, User
from sharedlib.enum.role import UserRole
from package.app.handlers import user_get_all, user_delete, user_update


@pytest.fixture

def admin_db(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    # Handlers read organization and memory tables too, so create the real schema.
    User.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    @contextmanager
    def get_session():
        session = factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    for module in (user_get_all, user_delete, user_update):
        monkeypatch.setattr(module, "get_sync_session", get_session)

    with factory() as session:
        session.add_all([
            User(
                user_id="tenant-a-user", email="same-a@example.test",
                display_name="Tenant A", hashed_password="x", role=UserRole.ADMIN,
                is_active=True, tenant_id="tenant-A", timezone="Asia/Kolkata",
                timezone_source="profile", timezone_confirmed=True,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            ),
            User(
                user_id="tenant-b-user", email="same-b@example.test",
                display_name="Tenant B", hashed_password="x", role=UserRole.MEMBER,
                is_active=True, tenant_id="tenant-B", timezone="UTC",
                timezone_source="unknown", timezone_confirmed=False,
                created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
            ),
        ])
        session.flush()
        session.add(User(
            user_id="tenant-a-member", email="member-a@example.test",
            display_name="Member A", hashed_password="x", role=UserRole.MEMBER,
            is_active=True, tenant_id="tenant-A", timezone="UTC",
            timezone_source="unknown", timezone_confirmed=False,
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc),
        ))
        session.flush()
        session.add(Organization(tenant_id="tenant-A", name="A Corp", slug="a-corp",
                                 owner_user_id="tenant-a-user"))
        session.flush()
        session.add_all([
            OrganizationMembership(tenant_id="tenant-A", user_id="tenant-a-user", role="ADMIN", is_active=True),
            OrganizationMembership(tenant_id="tenant-A", user_id="tenant-a-member", role="MEMBER", is_active=True),
        ])
        session.commit()

    yield factory
    engine.dispose()


def test_tenant_admin_only_lists_users_in_own_tenant(admin_db):
    result = user_get_all.GetAllHandler().process(
        {"method": "get_all", "request": {"tenant_id": "tenant-A"}}, "test"
    )
    assert result["code"] == 200
    assert sorted(row["user_id"] for row in result["response"]) == ["tenant-a-member", "tenant-a-user"]


def test_tenant_admin_cannot_change_or_deactivate_cross_tenant_user(admin_db):
    update_result = user_update.UpdateRoleHandler().process(
        {"method": "update_role", "request": {
            "user_id": "tenant-b-user", "tenant_id": "tenant-A", "role": "ADMIN",
        }}, "test"
    )
    delete_result = user_delete.UserDeleteHandler().process(
        {"method": "user_delete", "request": {
            "user_id": "tenant-b-user", "tenant_id": "tenant-A",
        }}, "test"
    )
    assert update_result["code"] == 404
    assert delete_result["code"] == 404
    with admin_db() as session:
        user = session.execute(select(User).where(User.user_id == "tenant-b-user")).scalar_one()
        assert user.role == UserRole.MEMBER
        assert user.is_active is True


def _req(method, **request):
    return {"method": method, "request": request}


def test_workspace_admin_can_change_role_and_deactivate_member(admin_db):
    update_result = user_update.UpdateRoleHandler().process(_req(
        "update_role", user_id="tenant-a-member", tenant_id="tenant-A",
        actor_user_id="tenant-a-user", role="VIEWER"), "test")
    delete_result = user_delete.UserDeleteHandler().process(_req(
        "user_delete", user_id="tenant-a-member", tenant_id="tenant-A",
        actor_user_id="tenant-a-user"), "test")
    assert update_result["code"] == 200
    assert delete_result["code"] == 204
    with admin_db() as session:
        user = session.execute(select(User).where(User.user_id == "tenant-a-member")).scalar_one()
        assert user.role == UserRole.VIEWER
        assert user.is_active is False
        assert user.auth_version == 2          # each change revokes existing access tokens


def test_non_admin_cannot_change_roles_or_deactivate(admin_db):
    update_result = user_update.UpdateRoleHandler().process(_req(
        "update_role", user_id="tenant-a-member", tenant_id="tenant-A",
        actor_user_id="tenant-a-member", role="ADMIN"), "test")
    delete_result = user_delete.UserDeleteHandler().process(_req(
        "user_delete", user_id="tenant-a-user", tenant_id="tenant-A",
        actor_user_id="tenant-a-member"), "test")
    missing_actor = user_update.UpdateRoleHandler().process(_req(
        "update_role", user_id="tenant-a-member", tenant_id="tenant-A", role="ADMIN"), "test")
    assert update_result["code"] == delete_result["code"] == missing_actor["code"] == 403


def test_workspace_owner_and_last_admin_are_protected(admin_db):
    demote = user_update.UpdateRoleHandler().process(_req(
        "update_role", user_id="tenant-a-user", tenant_id="tenant-A",
        actor_user_id="tenant-a-user", role="MEMBER"), "test")
    self_delete = user_delete.UserDeleteHandler().process(_req(
        "user_delete", user_id="tenant-a-user", tenant_id="tenant-A",
        actor_user_id="tenant-a-user"), "test")
    assert demote["code"] == 409 and self_delete["code"] == 409
    with admin_db() as session:
        owner = session.execute(select(User).where(User.user_id == "tenant-a-user")).scalar_one()
        assert owner.role == UserRole.ADMIN and owner.is_active is True


def test_by_email_returns_the_identity_fields_the_mcp_login_needs(admin_db):
    """The MCP OAuth callback maps a verified Google email to a user via by_email."""
    result = user_update.ByEmailHandler().process(_req("by_email", email="  SAME-A@Example.test "), "test")
    assert result["code"] == 200
    profile = result["response"]
    assert profile["user_id"] == "tenant-a-user"
    assert profile["tenant_id"] == "tenant-A" and profile["role"] == "ADMIN"
    assert profile["is_active"] is True and "auth_version" in profile
    assert "hashed_password" not in profile


def test_by_email_unknown_address_is_404(admin_db):
    result = user_update.ByEmailHandler().process(_req("by_email", email="nobody@example.test"), "test")
    assert result["code"] == 404
