"""
schemas/session.py — Session service request/response schemas.
Mirrors Devops_testing pattern:
  - model_config json_schema_extra examples on request schemas
  - Typed Optional fields on response schemas
  - Handler method documented in docstrings
"""
from __future__ import annotations
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime
from pydantic import Field
from .common import BaseModel


# ── Response schemas ──────────────────────────────────────────────────────────

class SessionRenameSchema(BaseModel):
    title: str


class SessionResponseSchema(BaseModel):
    """
    Returned by:
      POST /api/session   → method=session_create  → destination=EXCHANGE_SESSION
      GET  /api/session/{id} → method=session_get_single → destination=EXCHANGE_SESSION
    """
    session_id: str
    title: Optional[str] = "New chat"
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class MessageSchema(BaseModel):
    role: Literal["user", "assistant"]
    type: Literal["text", "action", "document_selector"] = "text"
    content: str = ""
    data: Dict[str, Any] = Field(default_factory=dict)
    id: Optional[int] = None
    created_at: Optional[str] = None


class HistoryResponseSchema(BaseModel):
    """
    Returned by:
      GET /api/session/{id}/history → method=history_get → destination=EXCHANGE_SESSION
    """
    session_id: str
    messages: List[MessageSchema] = Field(default_factory=list)
    # Present only when ?limit= was used: older messages exist before next_before_id.
    has_more: Optional[bool] = None
    next_before_id: Optional[int] = None
