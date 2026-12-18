"""Saved-memory request and response schemas."""
from __future__ import annotations
from datetime import datetime
from typing import Any, Literal
from pydantic import Field
from .common import BaseModel

MemoryCategory = Literal["preference", "profile", "project", "other"]


class UserMemoryWriteSchema(BaseModel):
    text: str = Field(min_length=1, max_length=200)
    category: MemoryCategory


class UserMemoryEnabledSchema(BaseModel):
    enabled: bool


class UserMemoryItemSchema(BaseModel):
    id: int
    text: str
    category: MemoryCategory
    source: Literal["auto", "user"]
    created_at: datetime | None = None
    updated_at: datetime | None = None


class UserMemoryListSchema(BaseModel):
    memory_enabled: bool = True
    memories: list[UserMemoryItemSchema] = Field(default_factory=list)


class UserProcedureItemSchema(BaseModel):
    skill_id: str
    name: str
    trigger_description: str
    preconditions: dict[str, Any] = Field(default_factory=dict)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    approval_policy: str
    version: int
    status: Literal["candidate", "active", "deprecated"]
    supporting_episode_ids: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class UserProcedureListSchema(BaseModel):
    procedures: list[UserProcedureItemSchema] = Field(default_factory=list)


class UserProcedureStatusSchema(BaseModel):
    skill_id: str
    version: int
    status: Literal["active", "deprecated"]
