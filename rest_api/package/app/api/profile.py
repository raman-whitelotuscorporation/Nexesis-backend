from __future__ import annotations
import logging

from fastapi import APIRouter, Depends, Request, Response

from package.app.api.call_service import acall_service
from package.app.auth.auth_bearer import JWTBearer
from package.app.schemas import (
    UserResponseSchema,
    UpdateProfileRequestSchema,
    ChangePasswordRequestSchema,
    BaseResponseSchema,
)
from package.app.settings import settings

logger = logging.getLogger(__name__)

profile_router = APIRouter(
    prefix="/profile",
    tags=["profile"],
    dependencies=[Depends(JWTBearer())],
)


@profile_router.get("")
async def get_me(
    request: Request,
    response: Response,
) -> UserResponseSchema | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    data = await acall_service(
        request_data={"method": "get_single", "request": {"user_id": user_id}},
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "User not found."}
    return data["response"]


@profile_router.put("")
async def update_me(
    req: UpdateProfileRequestSchema,
    request: Request,
    response: Response,
) -> UserResponseSchema | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    data = await acall_service(
        request_data={
            "method": "update",
            "request": {"user_id": user_id, **req.model_dump(exclude_unset=True)},
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "User not found."}
    return data["response"]


@profile_router.put("/password")
async def change_password(
    req: ChangePasswordRequestSchema,
    request: Request,
    response: Response,
) -> BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    data = await acall_service(
        request_data={
            "method": "change_password",
            "request": {
                "user_id": user_id,
                "current_password": req.current_password,
                "new_password": req.new_password,
            },
        },
        destination=settings.EXCHANGE_USER,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 400:
        return {"message": "Invalid current password."}
    if data["code"] == 404:
        return {"message": "User not found."}
    if data["code"] == 204:
        return Response(status_code=204)
    return data["response"]
