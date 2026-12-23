"""Organization and membership operations executed by the user service."""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, delete
from sqlalchemy.exc import IntegrityError

from sharedlib.base import BaseHandler
from sharedlib.db.tenant import tenant_scope
from sharedlib.db.models import (
    User,
    Organization,
    OrganizationMembership,
    OrganizationInvitation,
    UserMemory,
    UserMemorySetting,
    ConversationSummary,
)
from sharedlib.enum.role import UserRole
from sharedlib.responses import ServiceResponse
from package.app.db import get_sync_session


_ALLOWED_INVITE_ROLES = {UserRole.MEMBER.value}
# VIEWER exists in the legacy role enum, but the current gateway permission
# matrix does not give it read-only semantics. Do not grant that role through
# the new membership workflow until its permissions are explicitly defined.
_ALL_ROLES = {UserRole.ADMIN.value, UserRole.MEMBER.value}


def _now():
    return datetime.now(timezone.utc)


def _membership(db, tenant_id: str, user_id: str):
    return db.execute(
        select(OrganizationMembership).where(
            OrganizationMembership.tenant_id == tenant_id,
            OrganizationMembership.user_id == user_id,
            OrganizationMembership.is_active.is_(True),
        )
    ).scalars().first()


def _actor_is_admin(db, tenant_id: str, actor_id: str) -> bool:
    member = _membership(db, tenant_id, actor_id)
    return bool(member and member.role == UserRole.ADMIN.value)


def _invitation_payload(invitation: OrganizationInvitation) -> dict:
    return {
        "invitation_id": invitation.id,
        "email": invitation.email,
        "role": invitation.role,
        "expires_at": invitation.expires_at.isoformat(),
        "created_at": invitation.created_at.isoformat(),
    }


class OrganizationGetHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_get"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        user_id = str(request.get("user_id") or "").strip()
        if not tenant_id or not user_id:
            return ServiceResponse(400, "Missing organization identity")
        with get_sync_session() as db:
            membership = _membership(db, tenant_id, user_id)
            organization = db.get(Organization, tenant_id)
            if not membership or not organization:
                return ServiceResponse(404, "Organization membership not found")
            member_count = db.execute(
                select(func.count(OrganizationMembership.id)).where(
                    OrganizationMembership.tenant_id == tenant_id,
                    OrganizationMembership.is_active.is_(True),
                )
            ).scalar_one()
            return ServiceResponse(200, {
                "tenant_id": organization.tenant_id,
                "name": organization.name,
                "slug": organization.slug,
                "owner_user_id": organization.owner_user_id,
                "membership_role": membership.role,
                "member_count": int(member_count),
                "created_at": organization.created_at.isoformat(),
            })


class OrganizationMembersHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_members_list"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        user_id = str(request.get("user_id") or "").strip()
        if not tenant_id or not user_id:
            return ServiceResponse(400, "Missing organization identity")
        with get_sync_session() as db:
            if not _membership(db, tenant_id, user_id):
                return ServiceResponse(403, "Organization membership required")
            organization = db.get(Organization, tenant_id)
            if not organization:
                return ServiceResponse(404, "Organization not found")
            rows = db.execute(
                select(User, OrganizationMembership)
                .join(OrganizationMembership, OrganizationMembership.user_id == User.user_id)
                .where(
                    OrganizationMembership.tenant_id == tenant_id,
                    OrganizationMembership.is_active.is_(True),
                    User.is_active.is_(True),
                )
                .order_by(OrganizationMembership.joined_at.asc())
            ).all()
            return ServiceResponse(200, [
                {
                    "user_id": member.user_id,
                    "email": member.email,
                    "display_name": member.display_name,
                    "role": membership.role,
                    "is_active": member.is_active,
                    "joined_at": membership.joined_at.isoformat(),
                    "is_owner": member.user_id == organization.owner_user_id,
                }
                for member, membership in rows
            ])


class OrganizationInvitationsHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_invitations_list"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        user_id = str(request.get("user_id") or "").strip()
        if not tenant_id or not user_id:
            return ServiceResponse(400, "Missing organization identity")
        with get_sync_session() as db:
            if not _actor_is_admin(db, tenant_id, user_id):
                return ServiceResponse(403, "Organization administrator permission required")
            invitations = db.execute(
                select(OrganizationInvitation).where(
                    OrganizationInvitation.tenant_id == tenant_id,
                    OrganizationInvitation.accepted_at.is_(None),
                    OrganizationInvitation.expires_at > _now(),
                ).order_by(OrganizationInvitation.created_at.desc())
            ).scalars().all()
            return ServiceResponse(200, [_invitation_payload(item) for item in invitations])


class OrganizationInvitationReissueHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_invitation_reissue"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        actor_id = str(request.get("user_id") or "").strip()
        invitation_id = request.get("invitation_id")
        if not tenant_id or not actor_id or not invitation_id:
            return ServiceResponse(400, "Invalid invitation reissue request")

        with get_sync_session() as db:
            organization = db.execute(
                select(Organization).where(Organization.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            if not organization or not _actor_is_admin(db, tenant_id, actor_id):
                return ServiceResponse(403, "Organization administrator permission required")
            invitation = db.execute(
                select(OrganizationInvitation).where(
                    OrganizationInvitation.id == invitation_id,
                    OrganizationInvitation.tenant_id == tenant_id,
                    OrganizationInvitation.accepted_at.is_(None),
                ).with_for_update()
            ).scalars().first()
            if not invitation:
                return ServiceResponse(404, "Pending invitation not found")

            raw_token = secrets.token_urlsafe(32)
            invitation.token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            invitation.invited_by = actor_id
            invitation.expires_at = _now() + timedelta(days=7)
            invitation.created_at = _now()
            db.commit()
            db.refresh(invitation)
            return ServiceResponse(200, {
                **_invitation_payload(invitation),
                "invite_token": raw_token,
            })


class OrganizationInviteHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_invite"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        actor_id = str(request.get("user_id") or "").strip()
        email = str(request.get("email") or "").lower().strip()
        role = str(request.get("role") or UserRole.MEMBER.value).upper().strip()
        if not tenant_id or not actor_id or not email:
            return ServiceResponse(400, "Email and organization identity are required")
        if role not in _ALLOWED_INVITE_ROLES:
            return ServiceResponse(400, "New invitations may grant MEMBER only")

        now = _now()
        with get_sync_session() as db:
            organization = db.execute(
                select(Organization).where(Organization.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            if not organization:
                return ServiceResponse(404, "Organization not found")
            if not _actor_is_admin(db, tenant_id, actor_id):
                return ServiceResponse(403, "Organization administrator permission required")

            # Emails are unique across workspaces, so this lookup must not be tenant-scoped.
            with tenant_scope(None), get_sync_session() as global_db:
                existing_user = global_db.execute(select(User).where(User.email == email)).scalars().first()
            if existing_user:
                if existing_user.is_active and existing_user.tenant_id == tenant_id:
                    return ServiceResponse(409, "This person is already a workspace member")
                return ServiceResponse(409, "This email already belongs to an account; account transfer is not supported")

            existing_invite = db.execute(
                select(OrganizationInvitation).where(
                    OrganizationInvitation.tenant_id == tenant_id,
                    OrganizationInvitation.email == email,
                    OrganizationInvitation.accepted_at.is_(None),
                ).order_by(OrganizationInvitation.created_at.desc())
            ).scalars().first()
            if existing_invite and existing_invite.expires_at > now:
                return ServiceResponse(409, "An active invitation already exists for this email")

            raw_token = secrets.token_urlsafe(32)
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            expires_at = now + timedelta(days=7)
            if existing_invite:
                existing_invite.role = role
                existing_invite.token_hash = token_hash
                existing_invite.invited_by = actor_id
                existing_invite.expires_at = expires_at
                existing_invite.created_at = now
                invitation = existing_invite
            else:
                invitation = OrganizationInvitation(
                    tenant_id=tenant_id,
                    email=email,
                    role=role,
                    token_hash=token_hash,
                    invited_by=actor_id,
                    expires_at=expires_at,
                    created_at=now,
                )
                db.add(invitation)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                return ServiceResponse(409, "An active invitation already exists for this email")
            db.refresh(invitation)
            return ServiceResponse(201, {
                **_invitation_payload(invitation),
                "invite_token": raw_token,
            })


class OrganizationMemberRoleHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_member_role_update"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        actor_id = str(request.get("actor_user_id") or "").strip()
        target_id = str(request.get("user_id") or "").strip()
        new_role = str(request.get("role") or "").upper().strip()
        if not tenant_id or not actor_id or not target_id or new_role not in _ALL_ROLES:
            return ServiceResponse(400, "Invalid member role update")
        with get_sync_session() as db:
            organization = db.execute(
                select(Organization).where(Organization.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            if not organization or not _actor_is_admin(db, tenant_id, actor_id):
                return ServiceResponse(403, "Organization administrator permission required")
            user = db.execute(
                select(User).where(User.user_id == target_id, User.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            membership = _membership(db, tenant_id, target_id)
            if not membership or not user or not user.is_active:
                return ServiceResponse(404, "Active workspace member not found")
            if target_id == organization.owner_user_id and new_role != UserRole.ADMIN.value:
                return ServiceResponse(409, "The workspace owner must remain an administrator")
            if membership.role == UserRole.ADMIN.value and new_role != UserRole.ADMIN.value:
                admin_count = db.execute(
                    select(func.count(OrganizationMembership.id)).where(
                        OrganizationMembership.tenant_id == tenant_id,
                        OrganizationMembership.role == UserRole.ADMIN.value,
                        OrganizationMembership.is_active.is_(True),
                    )
                ).scalar_one()
                if int(admin_count) <= 1:
                    return ServiceResponse(409, "The workspace must retain at least one administrator")
            membership.role = new_role
            membership.updated_at = _now()
            user.role = UserRole(new_role)
            user.auth_version = int(user.auth_version or 0) + 1
            user.updated_at = _now()
            db.commit()
            return ServiceResponse(200, {
                "user_id": user.user_id,
                "role": new_role,
                "auth_version": user.auth_version,
            })


class OrganizationMemberRemoveHandler(BaseHandler):
    @staticmethod
    def name():
        return "organization_member_remove"

    def process(self, data: dict, corr_id: str):
        request = data.get("request", {}) or {}
        tenant_id = str(request.get("tenant_id") or "").strip()
        actor_id = str(request.get("actor_user_id") or "").strip()
        target_id = str(request.get("user_id") or "").strip()
        if not tenant_id or not actor_id or not target_id:
            return ServiceResponse(400, "Invalid member removal request")
        with get_sync_session() as db:
            organization = db.execute(
                select(Organization).where(Organization.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            if not organization or not _actor_is_admin(db, tenant_id, actor_id):
                return ServiceResponse(403, "Organization administrator permission required")
            user = db.execute(
                select(User).where(User.user_id == target_id, User.tenant_id == tenant_id).with_for_update()
            ).scalars().first()
            membership = _membership(db, tenant_id, target_id)
            if not membership or not user:
                return ServiceResponse(404, "Workspace member not found")
            if actor_id == target_id:
                return ServiceResponse(409, "You cannot remove your own workspace account")
            if target_id == organization.owner_user_id:
                return ServiceResponse(409, "The workspace owner cannot be removed")
            if membership.role == UserRole.ADMIN.value:
                admin_count = db.execute(
                    select(func.count(OrganizationMembership.id)).where(
                        OrganizationMembership.tenant_id == tenant_id,
                        OrganizationMembership.role == UserRole.ADMIN.value,
                        OrganizationMembership.is_active.is_(True),
                    )
                ).scalar_one()
                if int(admin_count) <= 1:
                    return ServiceResponse(409, "The workspace must retain at least one administrator")
            membership.is_active = False
            membership.updated_at = _now()
            user.is_active = False
            user.auth_version = int(user.auth_version or 0) + 1
            user.updated_at = _now()
            db.execute(delete(UserMemory).where(
                UserMemory.tenant_id == tenant_id, UserMemory.user_id == target_id,
            ))
            db.execute(delete(UserMemorySetting).where(
                UserMemorySetting.tenant_id == tenant_id, UserMemorySetting.user_id == target_id,
            ))
            db.execute(delete(ConversationSummary).where(
                ConversationSummary.tenant_id == tenant_id, ConversationSummary.user_id == target_id,
            ))
            db.commit()
            return ServiceResponse(204, "Workspace member deactivated")
