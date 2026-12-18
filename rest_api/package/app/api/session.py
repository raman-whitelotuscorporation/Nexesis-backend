from __future__ import annotations
import logging

from fastapi import APIRouter, Depends, Query, Request, Response

from package.app.api.call_service import acall_service
from package.app.auth.auth_bearer import JWTBearer
from package.app.schemas import (
    SessionResponseSchema,
    HistoryResponseSchema,
    BaseResponseSchema,
    SessionRenameSchema,
)
from package.app.settings import settings

logger = logging.getLogger(__name__)

session_router = APIRouter(
    prefix="/session",
    tags=["session"],
    dependencies=[Depends(JWTBearer())],
)


@session_router.post("")
async def create_session(
    request: Request,
    response: Response,
) -> SessionResponseSchema | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={"method": "session_create", "request": {"user_id": user_id, "tenant_id": tenant_id}},
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@session_router.get("/sessions")
async def list_sessions(
    request: Request,
    response: Response,
) -> list | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={"method": "session_get_all", "request": {"user_id": user_id, "tenant_id": tenant_id}},
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@session_router.get("/{session_id}/history")
async def get_history(
    session_id: str,
    request: Request,
    response: Response,
    limit: int | None = Query(None, ge=1, le=500, description="Return only the newest N messages."),
    before_id: int | None = Query(None, ge=1, description="With limit: page backwards from this message id."),
) -> HistoryResponseSchema | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={
            "method": "history_get",
            "request": {
                "session_id": session_id, "user_id": user_id, "tenant_id": tenant_id,
                "limit": limit, "before_id": before_id,
            },
        },
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "Session not found."}
    return data["response"]


@session_router.get("/{session_id}")
async def get_session(
    session_id: str,
    request: Request,
    response: Response,
) -> SessionResponseSchema | BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={
            "method": "session_get_single",
            "request": {"session_id": session_id, "user_id": user_id, "tenant_id": tenant_id},
        },
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "Session not found."}
    return data["response"]


@session_router.patch("/{session_id}")
async def rename_session(
    session_id: str,
    req: SessionRenameSchema,
    request: Request,
    response: Response,
) -> BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={
            "method": "session_rename",
            "request": {"session_id": session_id, "title": req.title, "user_id": user_id, "tenant_id": tenant_id},
        },
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@session_router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    request: Request,
    response: Response,
) -> BaseResponseSchema:
    user_id = request.state.credentials["sub"]
    tenant_id = request.state.credentials.get("tenant_id", "default")
    data = await acall_service(
        request_data={
            "method": "session_delete",
            "request": {"session_id": session_id, "user_id": user_id, "tenant_id": tenant_id},
        },
        destination=settings.EXCHANGE_SESSION,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 404:
        return {"message": "Session not found."}
    return data["response"]
