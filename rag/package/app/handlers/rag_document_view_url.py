"""
rag/handlers/rag_document_view_url.py
method: document_view_url
Returns a short-lived presigned S3 URL for the original uploaded file.
Same visibility rule as document_get_all: owner, ADMIN, or company-visible in the same tenant.
"""
from __future__ import annotations
import logging
from typing import TypedDict, Optional

from sqlalchemy import select

from sharedlib.base import BaseHandler
from sharedlib.responses import ServiceResponse
from package.app.handlers._tenant import require_tenant
from sharedlib.db.models import Document
from package.app.db import get_sync_session
from package.app.settings import settings
from package.app.s3 import presigned_view_url, PresignError
from sharedlib.document_delivery import document_content_disposition, safe_document_filename

logger = logging.getLogger(__name__)

URL_TTL_SECONDS = 300


class Request(TypedDict):
    doc_id: str
    user_id: Optional[str]
    user_role: Optional[str]
    tenant_id: Optional[str]


class DocumentViewUrlHandler(BaseHandler):
    @staticmethod
    def name():
        return "document_view_url"

    def process(self, data: dict, corr_id: str):
        request: Request = data.get("request", {})
        if not request or not request.get("doc_id"):
            return ServiceResponse(400, "Missing request data")

        tenant_id, tenant_error = require_tenant(request)
        if tenant_error is not None:
            return tenant_error
        user_id = request.get("user_id")
        user_role = str(request.get("user_role") or "MEMBER").upper()
        if not user_id:
            return ServiceResponse(400, "user_id is required")
        if settings.DOCUMENT_STORAGE_BACKEND != "s3":
            return ServiceResponse(409, "S3 document viewing is disabled for the configured storage backend")

        with get_sync_session() as db:
            doc = db.execute(
                select(Document).where(
                    Document.doc_id == request["doc_id"],
                    Document.tenant_id == tenant_id,
                )
            ).scalars().first()

            if not doc:
                return ServiceResponse(404, "Document not found")

            allowed = user_role == "ADMIN" or doc.user_id == user_id or bool(doc.company_visible)
            if not allowed:
                return ServiceResponse(403, "Not authorized to view this document")
            if str(getattr(doc.status, "value", doc.status)) != "COMPLETED":
                return ServiceResponse(409, "Document is not ready yet")

            if not doc.s3_key:
                return ServiceResponse(404, "The original file is not stored in S3 for this document")

            filename = safe_document_filename(doc.original_filename or doc.source or "document")
            mime_type = doc.mime_type or "application/octet-stream"
            disposition = document_content_disposition(filename, mime_type)
            try:
                url = presigned_view_url(
                    doc.s3_key,
                    filename,
                    mime_type,
                    URL_TTL_SECONDS,
                    disposition=disposition,
                )
            except PresignError as exc:
                logger.error("document_view_url doc_id=%s failed: %s", doc.doc_id, exc)
                return ServiceResponse(503, f"File storage unavailable: {exc}")
            return ServiceResponse(200, {
                "url": url,
                "expires_in": URL_TTL_SECONDS,
                "disposition": disposition,
                "filename": filename,
                "mime_type": mime_type,
            })
