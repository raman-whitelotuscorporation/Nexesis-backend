"""Idempotent document-ingestion handler.

Large extracted payloads are staged on a shared disk volume; RabbitMQ carries
only a small reference. Inline payloads remain supported for compatibility.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, TypedDict

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from sharedlib.base import BaseHandler
from sharedlib.db.models import Document, DocumentFile, DocumentUploadStaging, DocumentStatus
from sharedlib.responses import ServiceResponse
from package.app.handlers._tenant import require_tenant
from package.app.db import get_sync_session
from package.app.managers.ingest import compute_hash, ingest_text_with_id, delete_document
from package.app.managers.retriever import invalidate_search_cache
from package.app.settings import settings
from package.app.managers.vector_store import run_on_vector_loop
from package.app.storage import download_s3_file
from sharedlib.document_extractor import extract_document

logger = logging.getLogger(__name__)

_STALE_PROCESSING_MINUTES = 30


class Request(TypedDict, total=False):
    text: str
    source: Optional[str]
    file_type: Optional[str]
    file_size: Optional[int]
    mime_type: Optional[str]
    user_id: Optional[str]
    doc_id: Optional[str]
    s3_key: Optional[str]
    original_filename: Optional[str]
    page_chunks: Optional[list]
    segments: Optional[list[dict]]
    staging_path: Optional[str]
    tenant_id: Optional[str]
    content_hash: Optional[str]


class IngestFileHandler(BaseHandler):
    @staticmethod
    def name():
        return "ingest_file"

    def process(self, data: dict, corr_id: str):
        request: Request = data.get("request", {}) or {}
        tenant_id, tenant_error = require_tenant(request)
        if tenant_error is not None:
            return tenant_error
        staging_path = request.get("staging_path")
        doc_id = str(request.get("doc_id") or "")
        ingest_started = time.perf_counter()
        s3_key = request.get("s3_key")
        processing_failed = False
        try:
            staged = self._load_staged(staging_path)
            if settings.DOCUMENT_STORAGE_BACKEND == "postgres" and not doc_id:
                raise ValueError("Document id is required for PostgreSQL file storage")
            if settings.DOCUMENT_STORAGE_BACKEND == "s3" and not s3_key:
                raise ValueError("Original file is not available in S3 storage")
            if settings.DOCUMENT_STORAGE_BACKEND not in {"postgres", "s3"}:
                raise ValueError("DOCUMENT_STORAGE_BACKEND must be 'postgres' or 's3'")

            text = str(staged.get("text") or request.get("text") or "")
            raw_page_chunks = staged.get("page_chunks") or request.get("page_chunks") or []
            page_chunks = [
                (row[0], row[1])
                for row in raw_page_chunks
                if isinstance(row, (list, tuple)) and len(row) >= 2 and str(row[0]).strip()
            ]
            segments = staged.get("segments") or request.get("segments") or None
            has_segment_content = any(
                isinstance(item, dict) and str(item.get("text") or "").strip()
                for item in (segments or [])
            )
            has_page_content = bool(page_chunks)

            source = str(request.get("source") or "unknown").strip()
            if not source or len(source) > 255:
                raise ValueError("Document source must be between 1 and 255 characters")
            file_type = str(request.get("file_type") or "txt")
            file_size = request.get("file_size")
            if file_size is not None and int(file_size) > settings.MAX_DOCUMENT_SIZE_BYTES:
                raise ValueError("File exceeds the configured document size limit")
            mime_type = str(request.get("mime_type") or "application/octet-stream")
            user_id = request.get("user_id")
            original_filename = str(request.get("original_filename") or source)[:255]
            content_hash = str(request.get("content_hash") or "")[:64]
            original_file_data: bytes | None = None

            # New uploads carry only storage references through RabbitMQ. Extraction
            # and OCR run in this single RAG worker, never in the REST request process.
            if not text.strip() and not has_segment_content and not has_page_content:
                if settings.DOCUMENT_STORAGE_BACKEND == "s3":
                    original_file_data = download_s3_file(str(s3_key))
                else:
                    original_file_data = self._load_upload_staging(doc_id)
                if file_size is not None and len(original_file_data) != int(file_size):
                    raise ValueError("Original file size does not match the upload metadata")
                actual_hash = hashlib.sha256(original_file_data).hexdigest()
                if content_hash and actual_hash != content_hash:
                    raise ValueError("Original file checksum does not match the upload metadata")
                content_hash = content_hash or actual_hash
                extract_started = time.perf_counter()
                is_pdf = original_filename.casefold().endswith(".pdf")
                extracted = extract_document(
                    original_file_data,
                    original_filename,
                    include_combined_text=not is_pdf,
                    include_segments=not is_pdf,
                )
                text = extracted.text
                page_chunks = [tuple(row) for row in (extracted.page_chunks or [])]
                segments = extracted.segments or None
                # The extractor's combined text duplicates page/segment content.
                # Keep only the provenance-rich representation to lower peak RSS.
                if segments or page_chunks:
                    text = ""
                file_type = extracted.file_type
                mime_type = extracted.mime_type
                logger.info(
                    "rag_document_extracted doc_id=%s filename=%s chars=%d pages=%d segments=%d elapsed_ms=%d",
                    doc_id, original_filename, len(text), len(page_chunks),
                    len(segments or []), int((time.perf_counter() - extract_started) * 1000),
                )
                del extracted
                if settings.DOCUMENT_STORAGE_BACKEND == "s3":
                    # S3 already holds the source-of-truth binary; do not retain
                    # a second 20-MB copy while chunking and embedding.
                    del original_file_data
                    original_file_data = None
                if not text.strip() and not segments and not page_chunks:
                    raise ValueError("File has no extractable text.")

            if not text.strip() and not segments and not page_chunks:
                raise ValueError("Missing or empty document content")
            content_hash = content_hash or compute_hash(text)
            logger.info(
                "rag_file_ingest_started doc_id=%s backend=%s filename=%s text_chars=%d segments=%d pages=%d",
                doc_id, settings.DOCUMENT_STORAGE_BACKEND, original_filename,
                len(text), len(segments or []), len(page_chunks or []),
            )

            doc_id = self._create_document(
                request=request,
                source=source,
                file_type=file_type,
                file_size=file_size,
                mime_type=mime_type,
                user_id=user_id,
                s3_key=s3_key,
                original_filename=original_filename,
                content_hash=content_hash,
                tenant_id=tenant_id,
                original_file_data=original_file_data,
            )
            if not doc_id:
                existing = self._find_existing(content_hash, user_id, tenant_id)
                return ServiceResponse(409, f"Duplicate document: '{existing}'")
            del original_file_data

            try:
                _, chunk_count = run_on_vector_loop(
                    ingest_text_with_id(
                        text,
                        str(request.get("original_filename") or source),
                        doc_id,
                        user_id=user_id,
                        page_chunks=page_chunks or None,
                        segments=segments,
                    ),
                    timeout=settings.DOCUMENT_INGEST_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                logger.exception("RAG vector ingestion failed doc_id=%s error_type=%s", doc_id, type(exc).__name__)
                processing_failed = True
                self._mark_failed(doc_id, tenant_id, exc)
                # Best-effort: remove any partial vectors written before the failure.
                try:
                    run_on_vector_loop(delete_document(doc_id, tenant_id), timeout=30)
                except Exception as vec_exc:
                    logger.warning("Vector cleanup after ingest failure doc_id=%s: %s", doc_id, vec_exc)
                return ServiceResponse(422, "File ingestion failed")

            with get_sync_session() as db:
                doc = db.execute(select(Document).where(
                    Document.doc_id == doc_id, Document.tenant_id == tenant_id,
                )).scalars().first()
                if doc:
                    doc.chunk_count = chunk_count
                    doc.status = DocumentStatus.COMPLETED
                    doc.updated_at = datetime.now(timezone.utc)
                    db.commit()
            invalidate_search_cache()
            logger.info(
                "rag_file_ingest_completed doc_id=%s chunks=%d elapsed_ms=%d",
                doc_id, chunk_count, int((time.perf_counter() - ingest_started) * 1000),
            )

            return ServiceResponse(201, {
                "doc_id": doc_id,
                "source": source,
                "chunk_count": chunk_count,
                "status": DocumentStatus.COMPLETED.value,
            })
        except ValueError as exc:
            processing_failed = True
            if doc_id:
                self._mark_failed(doc_id, tenant_id, exc)
            return ServiceResponse(422, str(exc))
        except Exception as exc:
            processing_failed = True
            if doc_id:
                self._mark_failed(doc_id, tenant_id, exc)
            logger.exception("Unhandled file-ingest error corr_id=%s: %s", corr_id, exc)
            return ServiceResponse(500, "File ingestion failed")
        finally:
            self._remove_staged(staging_path)
            if settings.DOCUMENT_STORAGE_BACKEND == "postgres" and doc_id and not processing_failed:
                self._remove_upload_staging(doc_id)
            # Keep the S3 source object when extraction/indexing fails. The
            # FAILED document can then be retried or diagnosed without forcing
            # the user to upload the original binary again.

    @staticmethod
    def _find_existing(content_hash: str, user_id: str | None, tenant_id: str) -> str:
        with get_sync_session() as db:
            existing = db.execute(
                select(Document.source).where(
                    Document.content_hash == content_hash,
                    Document.user_id == user_id,
                    Document.tenant_id == tenant_id,
                    Document.status != DocumentStatus.FAILED,
                )
            ).scalar_one_or_none()
        return str(existing or "an existing document")

    @staticmethod
    def _remove_vectors_best_effort(doc_id: str, tenant_id: str) -> None:
        """Delete vectors for doc_id; log but never raise."""
        try:
            run_on_vector_loop(delete_document(doc_id, tenant_id), timeout=30)
        except Exception as exc:
            logger.warning("Vector removal failed doc_id=%s: %s", doc_id, exc)

    @staticmethod
    def _create_document(
        *,
        request: Request,
        source: str,
        file_type: str,
        file_size: int | None,
        mime_type: str,
        user_id: str | None,
        s3_key: str | None,
        original_filename: str,
        content_hash: str,
        tenant_id: str,
        original_file_data: bytes | None = None,
    ) -> str | None:
        stale_cutoff = datetime.now(timezone.utc) - timedelta(minutes=_STALE_PROCESSING_MINUTES)
        with get_sync_session() as db:
            existing = db.execute(
                select(Document).where(
                    Document.content_hash == content_hash,
                    Document.user_id == user_id,
                    Document.tenant_id == tenant_id,
                    Document.status != DocumentStatus.FAILED,
                )
            ).scalars().first()

            if existing:
                if (
                    existing.doc_id == str(request.get("doc_id") or "")
                    and existing.status == DocumentStatus.PROCESSING
                ):
                    # REST reserves the PROCESSING row before it publishes the
                    # durable RabbitMQ job. Finish the storage hand-off here.
                    existing.source = source
                    existing.file_type = file_type
                    existing.file_size = file_size
                    existing.mime_type = mime_type
                    existing.original_filename = original_filename
                    existing.s3_key = s3_key
                    existing.updated_at = datetime.now(timezone.utc)
                    if settings.DOCUMENT_STORAGE_BACKEND == "postgres":
                        upload_staging = db.execute(
                            select(DocumentUploadStaging).where(
                                DocumentUploadStaging.doc_id == existing.doc_id
                            )
                        ).scalars().first()
                        if original_file_data is None:
                            if upload_staging is None or not upload_staging.file_data:
                                raise ValueError("Original file is missing from PostgreSQL upload staging")
                            original_file_data = bytes(upload_staging.file_data)
                        if len(original_file_data) > settings.MAX_DOCUMENT_SIZE_BYTES:
                            raise ValueError("Original file exceeds the configured document size limit")
                        if file_size is not None and len(original_file_data) != int(file_size):
                            raise ValueError("Original file size does not match the upload metadata")
                        if hashlib.sha256(original_file_data).hexdigest() != content_hash:
                            raise ValueError("Original file checksum does not match the upload metadata")
                        stored_file = db.execute(
                            select(DocumentFile).where(DocumentFile.doc_id == existing.doc_id)
                        ).scalars().first()
                        if stored_file is None:
                            db.add(DocumentFile(
                                doc_id=existing.doc_id,
                                file_data=original_file_data,
                            ))
                        if upload_staging is not None:
                            db.delete(upload_staging)
                    db.commit()
                    return existing.doc_id
                # A PROCESSING row older than the stale threshold is treated as
                # abandoned: remove its vectors then let the new upload replace it.
                if (
                    existing.status == DocumentStatus.PROCESSING
                    and existing.updated_at is not None
                    and existing.updated_at.replace(tzinfo=timezone.utc
                        if existing.updated_at.tzinfo is None else existing.updated_at.tzinfo)
                    < stale_cutoff
                ):
                    stale_id = existing.doc_id
                    db.delete(existing)
                    db.commit()
                    IngestFileHandler._remove_vectors_best_effort(stale_id, tenant_id)
                    # Fall through to create a fresh row below.
                else:
                    return None

            # Remove any FAILED row for the same hash so the new upload can proceed.
            failed_rows = db.execute(
                select(Document).where(
                    Document.content_hash == content_hash,
                    Document.user_id == user_id,
                    Document.tenant_id == tenant_id,
                    Document.status == DocumentStatus.FAILED,
                )
            ).scalars().all()
            for failed_doc in failed_rows:
                IngestFileHandler._remove_vectors_best_effort(failed_doc.doc_id, tenant_id)
            db.execute(
                Document.__table__.delete().where(
                    Document.content_hash == content_hash,
                    Document.user_id == user_id,
                    Document.tenant_id == tenant_id,
                    Document.status == DocumentStatus.FAILED,
                )
            )

            doc_id = str(request.get("doc_id") or uuid.uuid4())
            upload_staging = None
            if settings.DOCUMENT_STORAGE_BACKEND == "postgres":
                upload_staging = db.execute(
                    select(DocumentUploadStaging).where(DocumentUploadStaging.doc_id == doc_id)
                ).scalars().first()
                if original_file_data is None:
                    if upload_staging is None or not upload_staging.file_data:
                        raise ValueError("Original file is missing from PostgreSQL upload staging")
                    original_file_data = bytes(upload_staging.file_data)
                if len(original_file_data) > settings.MAX_DOCUMENT_SIZE_BYTES:
                    raise ValueError("Original file exceeds the configured document size limit")
                if file_size is not None and len(original_file_data) != int(file_size):
                    raise ValueError("Original file size does not match the upload metadata")
                if len(content_hash) == 64 and hashlib.sha256(original_file_data).hexdigest() != content_hash:
                    raise ValueError("Original file checksum does not match the upload metadata")

            document = Document(
                doc_id=doc_id,
                user_id=user_id,
                tenant_id=tenant_id,
                source=source,
                chunk_count=0,
                status=DocumentStatus.PROCESSING,
                file_type=file_type,
                original_filename=original_filename,
                mime_type=mime_type,
                file_size=file_size,
                content_hash=content_hash,
                s3_key=s3_key,
                updated_at=datetime.now(timezone.utc),
            )
            db.add(document)
            db.flush()  # document row first, for the RLS check
            if original_file_data is not None:
                db.add(DocumentFile(doc_id=doc_id, file_data=original_file_data))
            if upload_staging is not None:
                db.delete(upload_staging)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                return None
            return doc_id

    @staticmethod
    def _mark_failed(doc_id: str, tenant_id: str, exc: Exception) -> None:
        with get_sync_session() as db:
            doc = db.execute(select(Document).where(
                Document.doc_id == doc_id, Document.tenant_id == tenant_id,
            )).scalars().first()
            if doc:
                doc.status = DocumentStatus.FAILED
                doc.error_message = str(exc)[:500]
                doc.updated_at = datetime.now(timezone.utc)
                # Keep the original binary available for a retry/diagnosis.
                # Explicit document deletion owns removal of this file.
                db.commit()

    @staticmethod
    def _load_staged(path_value: str | None) -> dict:
        if not path_value:
            return {}
        root = Path(settings.INGEST_STAGING_ROOT).resolve()
        path = Path(path_value).resolve()
        if root not in path.parents:
            raise ValueError("Invalid ingestion staging path")
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except FileNotFoundError as exc:
            raise ValueError("Staged document content is no longer available") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Staged document content is invalid") from exc
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _load_upload_staging(doc_id: str) -> bytes:
        with get_sync_session() as db:
            row = db.execute(
                select(DocumentUploadStaging).where(DocumentUploadStaging.doc_id == doc_id)
            ).scalars().first()
            if row is None or not row.file_data:
                raise ValueError("Original file is missing from PostgreSQL upload staging")
            data = bytes(row.file_data)
        if len(data) > settings.MAX_DOCUMENT_SIZE_BYTES:
            raise ValueError("Original file exceeds the configured document size limit")
        return data

    @staticmethod
    def _remove_upload_staging(doc_id: str) -> None:
        """Delete a successfully consumed PostgreSQL upload payload."""
        try:
            with get_sync_session() as db:
                db.query(DocumentUploadStaging).filter(
                    DocumentUploadStaging.doc_id == doc_id
                ).delete(synchronize_session=False)
                db.commit()
        except Exception:
            logger.exception("Could not clean PostgreSQL upload staging doc_id=%s", doc_id)

    @staticmethod
    def _remove_staged(path_value: str | None) -> None:
        if not path_value:
            return
        root = Path(settings.INGEST_STAGING_ROOT).resolve()
        path = Path(path_value).resolve()
        if root not in path.parents:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Unable to remove staging file path=%s", path)
