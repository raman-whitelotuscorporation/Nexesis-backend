"""
chat/handlers/chat_stream.py
Legacy RabbitMQ chat_stream handler.

The HTTP /stream endpoint is the real SSE path. This handler remains for
internal dispatch callers and consumes the same typed agent event contract.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import logging
from typing import TypedDict, Optional, Any

from package.app.agent.agent import stream_agent_response
from sharedlib.base import BaseHandler
from sharedlib.responses import ServiceResponse
from sharedlib.db.models import ChatMessage
from sharedlib.chat.messages import encode_message
from package.app.db import get_sync_session
from package.app.handlers._helpers import (
    load_history_sync,
    save_assistant_message_sync,
)
from sqlalchemy import select
from sharedlib.db.models import ChatSession

logger = logging.getLogger(__name__)


class Request(TypedDict):
    session_id: str
    message: str
    user_id: Optional[str]
    user_role: Optional[str]
    tenant_id: Optional[str]
    display_message: Optional[str]


class RequestData(TypedDict):
    method: str
    request: Request


class ChatStreamHandler(BaseHandler):
    @staticmethod
    def name():
        return "chat_stream"

    def process(self, data: RequestData, corr_id: str):
        request: Request = data.get("request", {})
        if not request or not request.get("session_id") or not request.get("message"):
            return ServiceResponse(400, "Missing request data")

        session_id = request["session_id"].strip()
        message = request["message"].strip()
        user_id = request.get("user_id", "") or ""
        user_role = str(request.get("user_role") or "MEMBER").upper()
        tenant_id = str(request.get("tenant_id") or "default")
        timezone_name = str(request.get("timezone") or "UTC")
        timezone_source = str(request.get("timezone_source") or "unknown")
        timezone_confirmed = bool(request.get("timezone_confirmed", False))
        display_message = (request.get("display_message") or "").strip()
        action = self._parse_action(message) if message.startswith("__WL_ACTION__") else None
        if not display_message:
            display_message = str((action or {}).get("label") or "").strip()
        if not display_message and action and action.get("action") == "document_summary":
            display_message = "Summarize selected document"
        if not display_message:
            display_message = message

        if not session_id or not message or not user_id:
            return ServiceResponse(400, "Missing request data")

        with get_sync_session() as db:
            session = db.execute(
                select(ChatSession).where(
                    ChatSession.session_id == session_id,
                    ChatSession.tenant_id == tenant_id,
                )
            ).scalars().first()
            if not session or session.user_id != user_id:
                return ServiceResponse(403, "Forbidden")

            # Store only the user-visible text; internal action transport is never
            # written directly to chat history.
            is_action = action is not None
            db.add(ChatMessage(
                session_id=session_id,
                role="user",
                content=encode_message(
                    display_message or "Requested action",
                    message_type="action" if is_action else "text",
                    data=action if is_action else None,
                ),
            ))
            db.commit()
            history = load_history_sync(session_id, db, user_id=user_id, tenant_id=tenant_id)

        try:
            async def _collect():
                # All HTTP operations made by plugins during this agent turn share
                # keep-alive connections, then close them before asyncio.run() exits.
                from sharedlib.http_client import request_scoped_http_clients

                text_parts: list[str] = []
                selector: dict[str, Any] | None = None
                error: str | None = None
                async with request_scoped_http_clients():
                    async for event in stream_agent_response(
                        history,
                        session_id,
                        user_id=user_id,
                        user_role=user_role,
                        tenant_id=tenant_id,
                        current_message=message,
                        timezone_name=timezone_name,
                        timezone_source=timezone_source,
                        timezone_confirmed=timezone_confirmed,
                    ):
                        event_type = str(event.get("type") or "token")
                        payload = event.get("data") or {}
                        if event_type == "token":
                            text = str(payload.get("text") or "")
                            if text:
                                text_parts.append(text)
                        elif event_type == "replace":
                            final_text = str(payload.get("text") or "")
                            if final_text:
                                text_parts[:] = [final_text]
                        elif event_type == "document_selector":
                            operation = str(payload.get("operation") or "document_summary")
                            action_label = str(payload.get("action_label") or "Continue")
                            is_compare = operation == "document_comparison" or operation == "compare" or action_label.casefold().startswith("compare")
                            selector = {
                                "documents": payload.get("documents") or [],
                                "prompt": str(payload.get("prompt") or (
                                    "Sure — which documents would you like me to compare? Select at least two documents."
                                    if is_compare else "Which documents would you like me to continue with?"
                                )),
                                "operation": "document_comparison" if is_compare else operation,
                                "action_label": "Compare" if is_compare else action_label,
                                "multi_select": bool(payload.get("multi_select")) or is_compare,
                                "min_selection": max(2 if is_compare else 1, int(payload.get("min_selection") or (2 if is_compare else 1))),
                            }
                        elif event_type == "error":
                            error = str(payload.get("message") or "Something went wrong.")
                return "".join(text_parts), selector, error

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(contextvars.copy_context().run, asyncio.run, _collect())
                full_response, selector, error = future.result(timeout=300)
        except Exception as exc:
            logger.error("chat_stream agent error session=%s: %s", session_id, exc)
            return ServiceResponse(500, "Agent error")

        if selector:
            content = str(selector.get("prompt") or "Which document would you like me to summarize?")
            stored_type = "document_selector"
            stored_data = selector
        else:
            content = full_response or error or ""
            stored_type = "text"
            stored_data = None

        if content:
            try:
                # Re-check authenticated ownership at the write boundary instead
                # of relying only on the earlier session lookup.
                save_assistant_message_sync(
                    session_id,
                    content,
                    message_type=stored_type,
                    data=stored_data,
                    user_id=user_id,
                    tenant_id=tenant_id,
                )
            except Exception as exc:
                logger.warning("chat_stream save failed session=%s: %s", session_id, exc)

        response: dict[str, Any] = {
            "response": content,
            "session_id": session_id,
        }
        if selector:
            response["type"] = "document_selector"
            response["data"] = selector
        elif error:
            response["type"] = "error"
        else:
            response["type"] = "text"
        return ServiceResponse(200, response)

    @staticmethod
    def _parse_action(message: str) -> dict[str, Any] | None:
        import json
        prefix = "__WL_ACTION__"
        if not message.startswith(prefix):
            return None
        try:
            value = json.loads(message[len(prefix):])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return value if isinstance(value, dict) else None
