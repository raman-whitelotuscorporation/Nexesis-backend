"""Stable contracts shared by the memory services and tool router."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class SemanticFact:
    memory_id: str
    canonical_key: str
    text: str
    category: Literal["preference", "profile", "project", "other"]
    confidence: float
    importance: float
    source_reference: dict[str, Any]
    valid_from: str | None = None
    valid_until: str | None = None


@dataclass(frozen=True)
class Episode:
    episode_id: str
    objective: str
    event_summary: str
    outcome: Literal["success", "partial", "failed", "unknown"]
    entity_refs: list[dict[str, Any]] = field(default_factory=list)
    capability_ids: list[str] = field(default_factory=list)
    occurred_at: str | None = None
    source_reference: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Procedure:
    skill_id: str
    name: str
    trigger_description: str
    preconditions: dict[str, Any]
    steps: list[dict[str, Any]]
    required_capabilities: list[str]
    approval_policy: str
    version: int
    status: Literal["candidate", "active", "deprecated"]
    supporting_episode_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryContext:
    text: str
    semantic_fact_ids: list[str]
    episode_ids: list[str]
    procedure_ids: list[str]
    token_budget: int


class MemoryServiceProtocol(Protocol):
    async def retrieve_memory_context(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        query: str,
        *,
        token_budget: int,
    ) -> MemoryContext: ...

    async def record_episode(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        episode: Episode,
    ) -> str: ...

    async def upsert_semantic_fact(
        self,
        tenant_id: str,
        user_id: str,
        fact: SemanticFact,
    ) -> str: ...

    async def retrieve_procedures(
        self,
        tenant_id: str,
        user_id: str,
        query: str,
        *,
        capability_ids: list[str],
        limit: int,
    ) -> list[Procedure]: ...

    async def consolidate_turn_memory(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        turn_reference: dict[str, Any],
    ) -> None: ...
