from __future__ import annotations
import logging

from fastapi import APIRouter, Depends, Request, Response

from package.app.api.call_service import acall_service
from package.app.auth.auth_bearer import JWTBearer
from package.app.schemas import (
    UserResponseSchema,
    UpdateRoleRequestSchema,
    BaseResponseSchema,
)
from package.app.settings import settings

logger = logging.getLogger(__name__)

def _caller_tenant(request: Request) -> str:
    """Return tenant scope from the JWT already verified by JWTBearer."""
    credentials = getattr(request.state, "credentials", {}) or {}
    return str(credentials.get("tenant_id") or "")[:64]


def _caller_user_id(request: Request) -> str:
    credentials = getattr(request.state, "credentials", {}) or {}
    return str(credentials.get("sub") or "")


admin_router = APIRouter(
    prefix="/admin",
    tags=["admin"],
    dependencies=[Depends(JWTBearer())],
)


@admin_router.get("/users")
async def list_users(
    response: Response,
    request: Request = None,
) -> list[UserResponseSchema] | BaseResponseSchema:
    data = await acall_service(
        request_data={"method": "get_all", "request": {"tenant_id": _caller_tenant(request)}},
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 403:
        return {"message": "Forbidden."}
    return data["response"]


@admin_router.put("/users/{user_id}/role")
async def update_role(
    user_id: str,
    req: UpdateRoleRequestSchema,
    response: Response,
    request: Request = None,
) -> UserResponseSchema | BaseResponseSchema:
    data = await acall_service(
        request_data={
            "method": "update_role",
            "request": {
                "user_id": user_id,
                "role": req.role,
                "tenant_id": _caller_tenant(request),
                "actor_user_id": _caller_user_id(request),
            },
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "User not found."}
    if data["code"] == 403:
        return {"message": "Forbidden."}
    return data["response"]


@admin_router.delete("/users/{user_id}")
async def deactivate_user(
    user_id: str,
    response: Response,
    request: Request = None,
) -> BaseResponseSchema:
    data = await acall_service(
        request_data={"method": "user_delete", "request": {
            "user_id": user_id,
            "tenant_id": _caller_tenant(request),
            "actor_user_id": _caller_user_id(request),
        }},
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "User not found."}
    if data["code"] == 403:
        return {"message": "Forbidden."}
    if data["code"] == 204:
        return Response(status_code=204)
    return data["response"]
