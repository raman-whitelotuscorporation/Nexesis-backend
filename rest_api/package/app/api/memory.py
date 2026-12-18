"""User-controlled long-term memory API."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request, Response

from package.app.api.call_service import acall_service
from package.app.auth.auth_bearer import JWTBearer
from package.app.schemas import (
    BaseResponseSchema, UserMemoryEnabledSchema, UserMemoryItemSchema,
    UserMemoryListSchema, UserMemoryWriteSchema,
)
from package.app.schemas.memory import UserProcedureListSchema, UserProcedureStatusSchema
from package.app.settings import settings

memory_router = APIRouter(
    prefix="/memory", tags=["memory"], dependencies=[Depends(JWTBearer())],
)


def _identity(request: Request) -> dict[str, str]:
    credentials = request.state.credentials
    return {
        "user_id": str(credentials["sub"]),
        "tenant_id": str(credentials.get("tenant_id", "default")),
    }


async def _call(method: str, request_data: dict, response: Response):
    data = await acall_service(
        request_data={"method": method, "request": request_data},
        destination=settings.EXCHANGE_SESSION, source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@memory_router.get("", response_model=UserMemoryListSchema | BaseResponseSchema)
async def get_memories(request: Request, response: Response):
    return await _call("user_memory_get", _identity(request), response)


@memory_router.post("", response_model=UserMemoryItemSchema | BaseResponseSchema)
async def add_memory(req: UserMemoryWriteSchema, request: Request, response: Response):
    return await _call("user_memory_add", {**_identity(request), **req.model_dump()}, response)


@memory_router.patch("/{memory_id}", response_model=UserMemoryItemSchema | BaseResponseSchema)
async def update_memory(memory_id: int, req: UserMemoryWriteSchema, request: Request, response: Response):
    return await _call("user_memory_update", {
        **_identity(request), "memory_id": memory_id, **req.model_dump(),
    }, response)


@memory_router.delete("/{memory_id}", response_model=dict | BaseResponseSchema)
async def delete_memory(memory_id: int, request: Request, response: Response):
    return await _call("user_memory_delete", {**_identity(request), "memory_id": memory_id}, response)


@memory_router.delete("", response_model=dict | BaseResponseSchema)
async def clear_memories(request: Request, response: Response):
    return await _call("user_memory_clear", _identity(request), response)


@memory_router.put("/enabled", response_model=dict | BaseResponseSchema)
async def set_memory_enabled(req: UserMemoryEnabledSchema, request: Request, response: Response):
    return await _call("user_memory_set_enabled", {**_identity(request), **req.model_dump()}, response)


@memory_router.get("/procedures", response_model=UserProcedureListSchema | BaseResponseSchema)
async def get_procedures(
    request: Request,
    response: Response,
    limit: int = Query(20, ge=1, le=50),
):
    return await _call("user_procedure_review", {**_identity(request), "limit": limit}, response)


@memory_router.post(
    "/procedures/{skill_id}/{version}/activate",
    response_model=UserProcedureStatusSchema | BaseResponseSchema,
)
async def activate_procedure(
    skill_id: str,
    version: int,
    request: Request,
    response: Response,
):
    return await _call(
        "user_procedure_activate",
        {**_identity(request), "skill_id": skill_id, "version": version},
        response,
    )


@memory_router.post(
    "/procedures/{skill_id}/{version}/deprecate",
    response_model=UserProcedureStatusSchema | BaseResponseSchema,
)
async def deprecate_procedure(
    skill_id: str,
    version: int,
    request: Request,
    response: Response,
):
    return await _call(
        "user_procedure_deprecate",
        {**_identity(request), "skill_id": skill_id, "version": version},
        response,
    )
