from __future__ import annotations
import hashlib
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request, Response, UploadFile, File, Form
from starlette.concurrency import run_in_threadpool

from package.app.api.call_service import acall_service
from package.app.document_extractor import MIME_TYPES, SUPPORTED_EXTENSIONS
from package.app.auth.auth_bearer import JWTBearer
from package.app.s3 import upload_fileobj as s3_upload_fileobj, delete_file as s3_delete
from package.app.schemas import (
    IngestRequestSchema,
    IngestResponseSchema,
    SearchRequestSchema,
    SearchResponseSchema,
    DocumentInfoSchema,
    BaseResponseSchema,
)
from package.app.settings import settings
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sharedlib.db.database import AsyncSessionLocal
from sharedlib.db.models import Document, DocumentFile, DocumentUploadStaging, DocumentStatus, User
from sharedlib.communication import apublish_service
from sharedlib.security import compute_message_sig
from sharedlib.document_delivery import document_content_disposition, content_disposition_header, safe_document_filename
from package.app.document_file_tokens import (
    issue_document_file_token, verify_document_file_token, TOKEN_TTL_SECONDS,
)

logger = logging.getLogger(__name__)

rag_router = APIRouter(
    prefix="/rag",
    tags=["rag"],
    dependencies=[Depends(JWTBearer())],
)

# Signed file URLs are intentionally served by a separate router: the browser
# cannot attach the user's bearer token to a normal window.open navigation.
# The short-lived HMAC token is verified by this narrowly scoped endpoint.
document_file_router = APIRouter(prefix="/rag", tags=["rag-document-files"])

MAX_DOCUMENT_SIZE_MB = settings.MAX_DOCUMENT_SIZE_MB
_MAX_FILE_SIZE = MAX_DOCUMENT_SIZE_MB * 1024 * 1024


def _get_user_role(request: Request) -> str:
    creds = getattr(request.state, "credentials", None) or {}
    return str(creds.get("role") or creds.get("user_role") or "MEMBER").upper()


def _get_user_id(request: Request) -> str | None:
    """Extract user_id from JWT payload attached by JWTBearer."""
    creds = getattr(request.state, "credentials", None) or {}
    return creds.get("sub") or creds.get("user_id")


def _get_tenant_id(request: Request) -> str:
    creds = getattr(request.state, "credentials", None) or {}
    return str(creds.get("tenant_id") or creds.get("org_id") or settings.DEFAULT_TENANT_ID)[:64]


def _validate_source_label(source: str) -> str:
    value = str(source or "").strip()
    if not value:
        raise ValueError("Document source cannot be empty.")
    if len(value) > 255:
        raise ValueError("Document source must not exceed 255 characters.")
    return value


@rag_router.post("/ingest")
async def ingest(
    req: IngestRequestSchema,
    request: Request,
    response: Response,
) -> IngestResponseSchema | BaseResponseSchema:
    user_id = _get_user_id(request)
    data = await acall_service(
        request_data={
            "method": "ingest_text",
            "request": {"text": req.text, "source": req.source, "user_id": user_id, "user_role": _get_user_role(request), "tenant_id": _get_tenant_id(request)},
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 409:
        return {"message": "Document already exists."}
    return data["response"]


@rag_router.post("/ingest/file")
async def ingest_file(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    source: str = Form(default=""),
) -> IngestResponseSchema | BaseResponseSchema:
    """Accept and durably queue an original document; RAG performs extraction.

    The REST process only streams the original file to its configured storage
    backend. It never parses PDFs, runs OCR, builds chunks, or waits for vector
    ingestion, keeping large uploads away from the latency-sensitive API path.
    """
    user_id = _get_user_id(request)
    if not user_id:
        response.status_code = 401
        return {"message": "Authentication required."}

    submitted_filename = (file.filename or "unknown").replace("\\", "/")
    original_filename = submitted_filename.rsplit("/", 1)[-1]
    original_filename = "".join(
        char for char in original_filename if ord(char) >= 32 and ord(char) != 127
    )[:255] or "unknown"
    try:
        source_label = _validate_source_label(source or original_filename)
    except ValueError as exc:
        response.status_code = 422
        return {"message": str(exc)}

    extension = Path(original_filename).suffix.casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        response.status_code = 400
        return {
            "message": (
                f"File type '{extension or 'unknown'}' is not supported. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
        }

    backend = settings.DOCUMENT_STORAGE_BACKEND
    if backend not in {"postgres", "s3"}:
        response.status_code = 500
        return {"message": "DOCUMENT_STORAGE_BACKEND must be 'postgres' or 's3'."}
    if backend == "s3" and not settings.S3_BUCKET_NAME:
        response.status_code = 503
        return {"message": "S3 document storage is selected but S3_BUCKET_NAME is not configured."}

    upload_started = time.perf_counter()
    digest = hashlib.sha256()
    file_size = 0
    # UploadFile is backed by a spooled file. Hash in bounded blocks and rewind;
    # this avoids a second full-size Python bytes allocation for S3 uploads.
    while True:
        block = await file.read(1024 * 1024)
        if not block:
            break
        file_size += len(block)
        if file_size > _MAX_FILE_SIZE:
            response.status_code = 413
            return {"message": f"File too large. Maximum allowed size is {MAX_DOCUMENT_SIZE_MB} MB."}
        digest.update(block)
    if file_size == 0:
        response.status_code = 400
        return {"message": "File is empty."}
    content_hash = digest.hexdigest()
    tenant_id = _get_tenant_id(request)
    file_type = extension.lstrip(".")
    mime_type = MIME_TYPES.get(extension, "application/octet-stream")
    doc_id = str(uuid.uuid4())
    s3_key: str | None = None
    raw_for_postgres: bytes | None = None

    # Fast duplicate check avoids unnecessary S3/database staging. The unique
    # partial index remains the concurrency-safe arbiter for racing requests.
    async with AsyncSessionLocal() as db:
        existing = await db.execute(
            select(Document.doc_id).where(
                Document.content_hash == content_hash,
                Document.user_id == user_id,
                Document.tenant_id == tenant_id,
                Document.status != DocumentStatus.FAILED,
            ).limit(1)
        )
        if existing.scalar_one_or_none():
            response.status_code = 409
            return {"message": "This file is already in the knowledge base."}

    try:
        await file.seek(0)
        if backend == "s3":
            s3_key = f"{user_id}/{doc_id}/{original_filename}"
            await run_in_threadpool(
                s3_upload_fileobj, file.file, s3_key, file_size, mime_type
            )
        else:
            # PostgreSQL storage is retained for local/development deployments.
            # Production uses S3, so this bounded copy is not on the EC2 path.
            raw_for_postgres = await file.read(_MAX_FILE_SIZE + 1)
            if len(raw_for_postgres) != file_size:
                raise RuntimeError("Upload stream length changed while staging")
            if hashlib.sha256(raw_for_postgres).hexdigest() != content_hash:
                raise RuntimeError("Upload checksum changed while staging")

        async with AsyncSessionLocal() as db:
            db.add(Document(
                doc_id=doc_id,
                user_id=user_id,
                tenant_id=tenant_id,
                source=source_label,
                chunk_count=0,
                status=DocumentStatus.PROCESSING,
                file_type=file_type,
                original_filename=original_filename,
                mime_type=mime_type,
                file_size=file_size,
                content_hash=content_hash,
                s3_key=s3_key,
                updated_at=datetime.now(timezone.utc),
            ))
            try:
                await db.flush()  # document row first, for the RLS check
                if raw_for_postgres is not None:
                    db.add(DocumentUploadStaging(doc_id=doc_id, file_data=raw_for_postgres))
                await db.commit()
            except IntegrityError:
                await db.rollback()
                if s3_key:
                    await run_in_threadpool(s3_delete, s3_key)
                response.status_code = 409
                return {"message": "This file is already in the knowledge base."}

        # Publisher confirms plus mandatory routing ensure the document is not
        # reported as accepted unless RabbitMQ has a bound RAG queue.
        publish_corr_id = str(uuid.uuid4())
        publish_signature = compute_message_sig(
            settings.INTERNAL_SECRET, "ingest_file", str(user_id), str(tenant_id), publish_corr_id
        )
        await apublish_service(
            request_data={
                "method": "ingest_file",
                "request": {
                    "doc_id": doc_id,
                    "source": source_label,
                    "file_type": file_type,
                    "mime_type": mime_type,
                    "file_size": file_size,
                    "content_hash": content_hash,
                    "user_id": user_id,
                    "tenant_id": tenant_id,
                    "s3_key": s3_key,
                    "original_filename": original_filename,
                    "user_role": _get_user_role(request),
                },
            },
            destination=settings.EXCHANGE_RAG_INGEST,
            source=settings.EXCHANGE_REST_API,
            corr_id=publish_corr_id,
            meta_extra={"x-wl-sig": publish_signature},
        )
    except Exception as exc:
        logger.exception("Document upload could not be durably queued doc_id=%s", doc_id)
        try:
            async with AsyncSessionLocal() as db:
                doc = await db.execute(select(Document).where(Document.doc_id == doc_id))
                row = doc.scalars().first()
                if row:
                    row.status = DocumentStatus.FAILED
                    row.error_message = "Document could not be queued for processing. Please retry."
                    row.updated_at = datetime.now(timezone.utc)
                    # Preserve PostgreSQL staging too: publisher confirmation
                    # can be ambiguous, and the worker may still receive the job.
                    await db.commit()
        except Exception:
            logger.exception("Could not mark unqueued document as failed doc_id=%s", doc_id)
        # Publisher-confirm failure can be ambiguous: RabbitMQ may have accepted
        # the message even if the confirm was lost. Retain the S3 source so a
        # delivered job can still complete and an operator can retry if needed.
        response.status_code = 503
        return {"message": "Document processing is temporarily unavailable. Please retry the upload."}
    finally:
        await file.close()

    logger.info(
        "document_upload_accepted doc_id=%s backend=%s size_bytes=%d elapsed_ms=%d",
        doc_id, backend, file_size, int((time.perf_counter() - upload_started) * 1000),
    )
    response.status_code = 202
    return {
        "doc_id": doc_id,
        "source": source_label,
        "chunk_count": 0,
        "status": DocumentStatus.PROCESSING,
    }


@rag_router.post("/search")
async def search(
    req: SearchRequestSchema,
    request: Request,
    response: Response,
) -> SearchResponseSchema | BaseResponseSchema:
    user_id = _get_user_id(request)
    data = await acall_service(
        request_data={
            "method": "search",
            "request": {"query": req.query, "top_k": req.top_k, "user_id": user_id, "user_role": _get_user_role(request), "tenant_id": _get_tenant_id(request)},
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@rag_router.get("/documents")
async def list_documents(
    request: Request,
    response: Response,
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[DocumentInfoSchema] | BaseResponseSchema:
    user_id = _get_user_id(request)
    data = await acall_service(
        request_data={
            "method": "document_get_all",
            "request": {"user_id": user_id, "user_role": _get_user_role(request), "tenant_id": _get_tenant_id(request), "limit": limit, "offset": offset},
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@rag_router.delete("/document/{doc_id}")
async def delete_document(
    doc_id: str,
    request: Request,
    response: Response,
) -> BaseResponseSchema:
    user_id = _get_user_id(request)
    data = await acall_service(
        request_data={
            "method": "document_delete",
            "request": {"doc_id": doc_id, "user_id": user_id, "user_role": _get_user_role(request), "tenant_id": _get_tenant_id(request)},
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    if data["code"] == 403:
        return {"message": "Not authorized to delete this document."}
    return data["response"]


@rag_router.post("/document/{doc_id}/publish")
async def publish_document(
    doc_id: str,
    request: Request,
    response: Response,
    published: bool = True,
):
    user_id = _get_user_id(request)
    data = await acall_service(
        request_data={
            "method": "document_publish",
            "request": {
                "doc_id": doc_id,
                "user_id": user_id,
                "user_role": _get_user_role(request),
                "tenant_id": _get_tenant_id(request),
                "company_visible": published,
            },
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    return data["response"]


@rag_router.get("/document/{doc_id}/view-url")
async def document_view_url(
    doc_id: str,
    request: Request,
    response: Response,
):
    user_id = _get_user_id(request)
    if not user_id:
        response.status_code = 401
        return {"message": "Authentication required."}
    tenant_id = _get_tenant_id(request)
    user_role = _get_user_role(request)

    if settings.DOCUMENT_STORAGE_BACKEND == "postgres":
        async with AsyncSessionLocal() as db:
            doc = (await db.execute(
                select(Document).where(
                    Document.doc_id == doc_id, Document.tenant_id == tenant_id,
                )
            )).scalars().first()
            if not doc:
                response.status_code = 404
                return {"message": "Document not found."}
            allowed = user_role == "ADMIN" or doc.user_id == user_id or bool(doc.company_visible)
            if not allowed:
                response.status_code = 403
                return {"message": "Not authorized to view this document."}
            if str(getattr(doc.status, "value", doc.status)) != "COMPLETED":
                response.status_code = 409
                return {"message": "Document is not ready yet."}
            file_record = (await db.execute(
                select(DocumentFile).where(DocumentFile.doc_id == doc_id)
            )).scalars().first()
            if not file_record or not file_record.file_data:
                response.status_code = 404
                return {"message": "The original document is not stored in PostgreSQL."}

        filename = safe_document_filename(doc.original_filename or doc.source or "document")
        mime_type = doc.mime_type or "application/octet-stream"
        disposition = document_content_disposition(filename, mime_type)
        token = issue_document_file_token(
            doc_id=doc_id, tenant_id=tenant_id, user_id=user_id, user_role=user_role,
        )
        file_url = request.url_for("serve_postgres_document_file", doc_id=doc_id)
        return {
            "url": f"{file_url}?token={quote(token, safe='')}",
            "expires_in": TOKEN_TTL_SECONDS,
            "disposition": disposition,
            "filename": filename,
        }

    if settings.DOCUMENT_STORAGE_BACKEND != "s3":
        response.status_code = 500
        return {"message": "DOCUMENT_STORAGE_BACKEND must be 'postgres' or 's3'."}

    data = await acall_service(
        request_data={
            "method": "document_view_url",
            "request": {
                "doc_id": doc_id,
                "user_id": user_id,
                "user_role": user_role,
                "tenant_id": tenant_id,
            },
        },
        destination=settings.EXCHANGE_RAG,
        source=settings.EXCHANGE_REST_API,
    )
    response.status_code = data["code"]
    body = data.get("response")
    if data["code"] == 200:
        return body
    if isinstance(body, dict) and body.get("message"):
        return {"message": str(body["message"])}
    return {"message": f"Could not open document (service returned {data['code']})."}


@document_file_router.get(
    "/document/{doc_id}/file",
    name="serve_postgres_document_file",
)
async def serve_postgres_document_file(doc_id: str, token: str = Query(...)):
    """Serve a PostgreSQL BYTEA original using a five-minute, scoped URL token."""
    if settings.DOCUMENT_STORAGE_BACKEND != "postgres":
        return Response(status_code=404)
    claims = verify_document_file_token(token)
    if not claims or claims.get("doc_id") != doc_id:
        return Response(status_code=403, content="Invalid or expired document link")

    async with AsyncSessionLocal() as db:
        user = (await db.execute(
            select(User).where(
                User.user_id == claims["user_id"],
                User.tenant_id == claims["tenant_id"],
                User.is_active.is_(True),
            )
        )).scalars().first()
        doc = (await db.execute(
            select(Document).where(
                Document.doc_id == doc_id,
                Document.tenant_id == claims["tenant_id"],
            )
        )).scalars().first()
        if not user or not doc:
            return Response(status_code=404)
        live_role = str(getattr(user.role, "value", user.role) or "MEMBER").upper()
        allowed = live_role == "ADMIN" or doc.user_id == user.user_id or bool(doc.company_visible)
        if not allowed:
            return Response(status_code=403, content="Not authorized to view this document")
        if str(getattr(doc.status, "value", doc.status)) != "COMPLETED":
            return Response(status_code=409, content="Document is not ready yet")
        file_record = (await db.execute(
            select(DocumentFile).where(DocumentFile.doc_id == doc_id)
        )).scalars().first()
        if not file_record or not file_record.file_data:
            return Response(status_code=404, content="Original document is not stored")
        body = bytes(file_record.file_data)
        filename = doc.original_filename or doc.source or "document"
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1] or "document"
        mime_type = doc.mime_type or "application/octet-stream"

    disposition = document_content_disposition(filename, mime_type)
    headers = {
        "Content-Disposition": content_disposition_header(disposition, filename),
        "Content-Length": str(len(body)),
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
    }
    return Response(content=body, media_type=mime_type, headers=headers)
