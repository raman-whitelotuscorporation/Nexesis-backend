"""
schemas/rag.py — RAG service request/response schemas.
Mirrors Devops_testing pattern:
  - PositiveField from common for numeric constraints
  - model_config json_schema_extra examples on every request schema
  - Typed Optional fields on response schemas
  - Handler method documented in docstrings
"""
from __future__ import annotations
from typing import Optional, List
from pydantic import Field
from sharedlib.enum.document import DocumentStatus
from .common import BaseModel


# ── Request schemas ───────────────────────────────────────────────────────────

class IngestRequestSchema(BaseModel):
    """
    Used by:
      POST /api/rag/ingest
        → method=ingest_text → destination=EXCHANGE_RAG, source=EXCHANGE_REST_API
        → handler: ingest() in rag/handlers/rag_handlers.py
    """
    text: str = Field(min_length=10, description="Text content to ingest")
    source: str = Field(min_length=1, max_length=255, description="Document source label")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "text": "Nexesis is a self-hosted AI assistant platform...",
                "source": "company-handbook.txt",
            }]
        }
    }


class SearchRequestSchema(BaseModel):
    """
    Used by:
      POST /api/rag/search
        → method=search → destination=EXCHANGE_RAG, source=EXCHANGE_REST_API
        → handler: search_docs() in rag/handlers/rag_handlers.py
    """
    query: str = Field(min_length=1, max_length=4000, description="Search query")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of results to return")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "query": "What is the leave policy?",
                "top_k": 3,
            }]
        }
    }


# ── Response schemas ──────────────────────────────────────────────────────────

class SearchResultSchema(BaseModel):
    chunk_id: str
    source: str
    content: str
    score: float
    page_number: Optional[int] = None
    doc_id: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class SearchResponseSchema(BaseModel):
    """
    Returned by:
      POST /api/rag/search → method=search → destination=EXCHANGE_RAG
    """
    query: str
    results: List[SearchResultSchema] = []


class DocumentInfoSchema(BaseModel):
    """
    Returned by:
      GET /api/rag/documents → method=document_get_all → destination=EXCHANGE_RAG
    """
    doc_id: str
    source: str
    chunk_count: int
    status: DocumentStatus
    file_type: Optional[str] = None
    mime_type: Optional[str] = None
    file_size: Optional[int] = None
    user_id: Optional[str] = None
    tenant_id: Optional[str] = None
    company_visible: bool = False
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class IngestResponseSchema(BaseModel):
    """
    Returned by:
      POST /api/rag/ingest      → method=ingest_text  → destination=EXCHANGE_RAG
      POST /api/rag/ingest/file → method=ingest_file  → destination=EXCHANGE_RAG
    """
    doc_id: str
    source: str
    chunk_count: int
    status: DocumentStatus
