"""
test_qa_system.py — Production-ready Document Q&A system tests.

Covers:
- Tenant isolation (user_id scoping)
- Per-page chunk metadata
- Source citations in results
- Duplicate detection per user
- Ownership enforcement on delete
- Retriever user_id filtering
- Score threshold filtering
- Ingest helpers (chunking, hashing)
- Document status lifecycle
- Multi-document retrieval
- Empty/corrupted document handling
- Large document chunking
"""
from __future__ import annotations
import uuid
import hashlib
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timezone

from sharedlib.db.models import Document, DocumentStatus
from sharedlib.schemas.schemas import SearchResult, DocumentInfo
from package.app.managers.ingest import compute_hash, _chunk_text


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def legacy_default_tenant(monkeypatch):
    """These tests are not about tenancy; use the documented single-tenant fallback.

    Strict fail-closed behaviour (no tenant_id -> 400) is covered in test_tenant_guard.py.
    """
    from package.app.settings import settings
    monkeypatch.setattr(settings, "ALLOW_DEFAULT_TENANT_FALLBACK", True)

USER_A = "user-aaa-111"
USER_B = "user-bbb-222"

POLICY_TEXT = (
    "Employees are entitled to 24 annual leave days per calendar year. "
    "Leave must be approved by the line manager at least two weeks in advance. "
    "Unused leave can be carried over up to a maximum of 5 days. "
) * 20  # repeat to get multiple chunks

RESUME_TEXT = (
    "Sunil Kunkekar — Backend Engineer. "
    "Skills: Python, FastAPI, PostgreSQL, Docker, AWS. "
    "Experience: 5 years building microservices. "
) * 20


@pytest.fixture
def policy_text():
    return POLICY_TEXT


@pytest.fixture
def resume_text():
    return RESUME_TEXT


def _make_doc(user_id=USER_A, source="test.txt", status=DocumentStatus.COMPLETED,
              content_hash=None, file_type="txt"):
    doc = MagicMock(spec=Document)
    doc.doc_id = str(uuid.uuid4())
    doc.user_id = user_id
    doc.source = source
    doc.chunk_count = 3
    doc.status = status
    doc.file_type = file_type
    doc.mime_type = "text/plain"
    doc.file_size = 1024
    doc.content_hash = content_hash or compute_hash(source + user_id)
    doc.error_message = None
    doc.created_at = datetime.now(timezone.utc)
    doc.updated_at = datetime.now(timezone.utc)
    return doc


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Ingest helpers
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestHelpers:
    def test_compute_hash_deterministic(self, policy_text):
        assert compute_hash(policy_text) == compute_hash(policy_text)

    def test_compute_hash_length(self, policy_text):
        assert len(compute_hash(policy_text)) == 64

    def test_compute_hash_different_texts(self):
        assert compute_hash("hello") != compute_hash("world")

    def test_chunk_text_produces_chunks(self, policy_text):
        chunks = _chunk_text(policy_text)
        assert len(chunks) > 1

    def test_chunk_text_empty_returns_empty(self):
        assert _chunk_text("   ") == []

    def test_chunk_text_short_single_chunk(self):
        chunks = _chunk_text("hello world")
        assert len(chunks) == 1
        assert chunks[0] == "hello world"

    def test_chunk_text_overlap(self):
        from package.app.settings import settings
        size = max(settings.RAG_CHUNK_SIZE, 50)
        overlap = min(settings.RAG_CHUNK_OVERLAP, size // 3)
        step = size - overlap
        words = " ".join(f"word{i}" for i in range(size * 3))
        chunks = _chunk_text(words)
        assert len(chunks) >= 2
        # The second chunk starts `step` words in, so it re-includes the last `overlap` words of chunk 0.
        assert chunks[1].split()[0] == f"word{step}"
        assert set(chunks[0].split()) & set(chunks[1].split())

    def test_large_document_chunked(self):
        large = " ".join([f"word{i}" for i in range(5000)])
        chunks = _chunk_text(large)
        assert len(chunks) > 5


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Document model
# ═══════════════════════════════════════════════════════════════════════════════

class TestDocumentModel:
    def test_user_id_stored(self):
        doc = Document(
            doc_id=str(uuid.uuid4()),
            user_id=USER_A,
            source="policy.pdf",
            chunk_count=0,
            status=DocumentStatus.PENDING,
        )
        assert doc.user_id == USER_A

    def test_status_lifecycle(self):
        doc = Document(doc_id=str(uuid.uuid4()), source="f.txt", chunk_count=0)
        doc.status = DocumentStatus.PROCESSING
        assert doc.status == DocumentStatus.PROCESSING
        doc.status = DocumentStatus.COMPLETED
        assert doc.status == DocumentStatus.COMPLETED

    def test_failed_with_error_message(self):
        doc = Document(
            doc_id=str(uuid.uuid4()),
            source="bad.pdf",
            chunk_count=0,
            status=DocumentStatus.FAILED,
            error_message="PDF parse error",
        )
        assert doc.status == DocumentStatus.FAILED
        assert "PDF" in doc.error_message

    def test_all_metadata_fields(self):
        doc = Document(
            doc_id=str(uuid.uuid4()),
            user_id=USER_A,
            source="report.pdf",
            chunk_count=5,
            status=DocumentStatus.COMPLETED,
            file_type="pdf",
            mime_type="application/pdf",
            file_size=102400,
            content_hash="abc123",
        )
        assert doc.file_type == "pdf"
        assert doc.file_size == 102400
        assert doc.content_hash == "abc123"
        assert doc.user_id == USER_A


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: SearchResult schema
# ═══════════════════════════════════════════════════════════════════════════════

class TestSearchResultSchema:
    def test_includes_page_number(self):
        r = SearchResult(
            chunk_id="c1", doc_id="d1", source="policy.pdf",
            content="24 annual leave days", score=0.85, page_number=3,
        )
        assert r.page_number == 3
        assert r.doc_id == "d1"

    def test_page_number_optional(self):
        r = SearchResult(
            chunk_id="c1", doc_id="d1", source="doc.txt",
            content="some text", score=0.7,
        )
        assert r.page_number is None

    def test_document_info_has_user_id(self):
        info = DocumentInfo(
            doc_id="d1", source="f.txt", chunk_count=3,
            status=DocumentStatus.COMPLETED, user_id=USER_A,
        )
        assert info.user_id == USER_A


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Retriever — tenant isolation and score filtering
# ═══════════════════════════════════════════════════════════════════════════════

class TestRetrieverTenantIsolation:
    """search() is hybrid (semantic + lexical, fused). Stub the DB stages, test the logic."""

    @staticmethod
    def _row(cid, content, score, page=None, source="doc.txt"):
        return {"chunk_id": cid, "doc_id": "d1", "source": source, "content": content,
                "page_number": page, "score": score, "metadata": {}}

    @staticmethod
    async def _search(monkeypatch, semantic_rows, *, lexical_rows=(), **kwargs):
        from unittest.mock import AsyncMock
        from package.app.managers import retriever
        from package.app.settings import settings
        monkeypatch.setattr(settings, "RAG_CACHE_ENABLED", False)
        monkeypatch.setattr(settings, "RAG_RERANK_ENABLED", False)
        monkeypatch.setattr(settings, "RAG_MIN_SEMANTIC_SCORE", 0.3)
        monkeypatch.setattr(settings, "RAG_MIN_LEXICAL_SCORE", 0.9)
        pool = MagicMock()
        pool.acquire.return_value = AsyncMock(
            __aenter__=AsyncMock(return_value=AsyncMock()), __aexit__=AsyncMock(return_value=False))
        sem = AsyncMock(return_value=list(semantic_rows))
        lex = AsyncMock(return_value=list(lexical_rows))
        monkeypatch.setattr(retriever, "embed", lambda texts, **kw: [[0.1] * 384])
        monkeypatch.setattr(retriever, "get_pool", AsyncMock(return_value=pool))
        monkeypatch.setattr(retriever, "_semantic", sem)
        monkeypatch.setattr(retriever, "_lexical", lex)
        results = await retriever.search(kwargs.pop("query", "leave policy"), **kwargs)
        return results, sem

    @pytest.mark.asyncio
    async def test_user_and_tenant_are_passed_to_the_query(self, monkeypatch):
        rows = [self._row("c1", "24 leave days", 0.85, page=1, source="policy.pdf")]
        results, sem = await self._search(monkeypatch, rows, top_k=3, user_id=USER_A, tenant_id="tenant-1")
        args = sem.call_args.args
        assert USER_A in args and "tenant-1" in args
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_no_tenant_or_no_user_returns_nothing_and_never_queries(self, monkeypatch):
        rows = [self._row("c1", "secret", 0.9)]
        results, sem = await self._search(monkeypatch, rows, user_id=USER_A)             # no tenant
        assert results == [] and not sem.called
        results, sem = await self._search(monkeypatch, rows, tenant_id="tenant-1")       # no user
        assert results == [] and not sem.called

    @pytest.mark.asyncio
    async def test_score_threshold_filters_low_scores(self, monkeypatch):
        rows = [self._row("c1", "relevant", 0.5), self._row("c2", "irrelevant", 0.05)]
        results, _ = await self._search(monkeypatch, rows, top_k=5, user_id=USER_A, tenant_id="t")
        assert [r.content for r in results] == ["relevant"]

    @pytest.mark.asyncio
    async def test_page_number_and_source_are_preserved(self, monkeypatch):
        rows = [self._row("c1", "leave text", 0.8, page=5, source="policy.pdf")]
        results, _ = await self._search(monkeypatch, rows, top_k=3, user_id=USER_A, tenant_id="t")
        assert results[0].page_number == 5 and results[0].source == "policy.pdf"


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Ingest handlers — user_id scoping and duplicate detection
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestHandlerTenantScoping:

    def _mock_db(self, existing=None):
        db = MagicMock()
        result_mock = MagicMock()
        result_mock.scalars.return_value.first.return_value = existing
        db.execute.return_value = result_mock
        db.add = MagicMock()
        db.commit = MagicMock()
        return db

    def test_new_doc_succeeds(self):
        from package.app.handlers.rag_ingest import IngestTextHandler
        handler = IngestTextHandler()
        with patch("package.app.handlers.rag_ingest.get_sync_session") as ms, \
             patch("package.app.handlers.rag_ingest.ingest_text_with_id",
                   return_value=("doc-id", 3)):
            db = self._mock_db(existing=None)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process(
                {"request": {"text": POLICY_TEXT, "source": "p.txt", "user_id": USER_A}}, "c")
        assert resp["code"] == 201

    def test_duplicate_same_user_rejected(self):
        from package.app.handlers.rag_ingest import IngestTextHandler
        handler = IngestTextHandler()
        existing = _make_doc(user_id=USER_A, content_hash=compute_hash(POLICY_TEXT))
        with patch("package.app.handlers.rag_ingest.get_sync_session") as ms:
            db = self._mock_db(existing=existing)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process(
                {"request": {"text": POLICY_TEXT, "source": "p.txt", "user_id": USER_A}}, "c")
        assert resp["code"] == 409

    def test_empty_text_rejected(self):
        from package.app.handlers.rag_ingest import IngestTextHandler
        handler = IngestTextHandler()
        # empty text check happens before DB access — no mock needed
        with patch("package.app.handlers.rag_ingest.get_sync_session") as ms:
            db = self._mock_db(existing=None)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"text": "  ", "source": "f.txt"}}, "c")
        assert resp["code"] == 400

    def test_missing_request_rejected(self):
        from package.app.handlers.rag_ingest import IngestTextHandler
        handler = IngestTextHandler()
        with patch("package.app.handlers.rag_ingest.get_sync_session") as ms:
            db = self._mock_db(existing=None)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {}}, "c")
        assert resp["code"] == 400


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Delete handler — ownership enforcement
# ═══════════════════════════════════════════════════════════════════════════════

class TestDeleteOwnership:

    def _mock_db(self, doc):
        db = MagicMock()
        result_mock = MagicMock()
        result_mock.scalars.return_value.first.return_value = doc
        db.execute.return_value = result_mock
        db.delete = MagicMock()
        db.commit = MagicMock()
        return db

    def test_owner_can_delete(self):
        from package.app.handlers.rag_document_delete import DocumentDeleteHandler
        handler = DocumentDeleteHandler()
        doc = _make_doc(user_id=USER_A)
        with patch("package.app.handlers.rag_document_delete.get_sync_session") as ms, \
             patch("package.app.handlers.rag_document_delete.delete_document", return_value=3):
            db = self._mock_db(doc)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"doc_id": doc.doc_id, "user_id": USER_A}}, "c")
        assert resp["code"] == 200
        assert resp["response"]["chunks_removed"] == 3

    def test_other_user_cannot_delete(self):
        from package.app.handlers.rag_document_delete import DocumentDeleteHandler
        handler = DocumentDeleteHandler()
        doc = _make_doc(user_id=USER_A)
        with patch("package.app.handlers.rag_document_delete.get_sync_session") as ms:
            db = self._mock_db(doc)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"doc_id": doc.doc_id, "user_id": USER_B}}, "c")
        assert resp["code"] == 403

    def test_already_deleted_document_is_an_idempotent_success(self):
        from package.app.handlers.rag_document_delete import DocumentDeleteHandler
        handler = DocumentDeleteHandler()
        with patch("package.app.handlers.rag_document_delete.get_sync_session") as ms:
            db = self._mock_db(None)
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"doc_id": "bad-id", "user_id": USER_A}}, "c")
        assert resp["code"] == 200
        assert resp["response"] == {"deleted": "bad-id", "chunks_removed": 0}


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: document_get_all — user scoping
# ═══════════════════════════════════════════════════════════════════════════════

class TestDocumentGetAll:

    def _mock_db(self, docs):
        db = MagicMock()
        result_mock = MagicMock()
        result_mock.scalars.return_value.all.return_value = docs
        db.execute.return_value = result_mock
        return db

    def test_returns_user_documents(self):
        from package.app.handlers.rag_document_get_all import DocumentGetAllHandler
        handler = DocumentGetAllHandler()
        doc = _make_doc(user_id=USER_A, source="a.txt")
        with patch("package.app.handlers.rag_document_get_all.get_sync_session") as ms:
            db = self._mock_db([doc])
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"user_id": USER_A}}, "c")
        assert resp["code"] == 200
        assert resp["response"][0]["user_id"] == USER_A

    def test_returns_empty_for_no_docs(self):
        from package.app.handlers.rag_document_get_all import DocumentGetAllHandler
        handler = DocumentGetAllHandler()
        with patch("package.app.handlers.rag_document_get_all.get_sync_session") as ms:
            db = self._mock_db([])
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {"user_id": USER_B}}, "c")
        assert resp["code"] == 200
        # ServiceResponse(200, []) wraps empty list as {"message": "OK"}
        # ServiceResponse(200, [...]) returns the list directly
        # Both are valid — just assert no documents are returned
        result = resp["response"]
        assert result == [] or result == {"message": "OK"}


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: Search handler — passes user_id, returns page citations
# ═══════════════════════════════════════════════════════════════════════════════

class TestSearchHandler:

    @staticmethod
    def _run(results, request, monkeypatch, seen=None):
        import asyncio
        from package.app.handlers import rag_search
        from package.app.managers.retriever import RetrievalResult

        async def fake_search_result(query, top_k=8, **kw):
            if seen is not None:
                seen.update(kw)
            return RetrievalResult(status="ok" if results else "empty", results=results)

        monkeypatch.setattr(rag_search, "search_result", fake_search_result)
        monkeypatch.setattr(rag_search, "run_on_vector_loop", lambda coro, timeout=None: asyncio.run(coro))
        return rag_search.SearchHandler().process({"request": request}, "c")

    def test_passes_user_and_tenant(self, monkeypatch):
        seen = {}
        resp = self._run([], {"query": "leave policy", "top_k": 3, "user_id": USER_A, "tenant_id": "t1"},
                         monkeypatch, seen)
        assert seen["user_id"] == USER_A and seen["tenant_id"] == "t1"
        assert resp["code"] == 200 and resp["response"]["status"] == "empty"

    def test_missing_query_returns_400(self):
        from package.app.handlers.rag_search import SearchHandler
        assert SearchHandler().process({"request": {}}, "c")["code"] == 400

    def test_missing_user_returns_400(self, monkeypatch):
        resp = self._run([], {"query": "x", "tenant_id": "t1"}, monkeypatch)
        assert resp["code"] == 400

    def test_returns_page_number_in_results(self, monkeypatch):
        result = SearchResult(chunk_id="c1", doc_id="d1", source="policy.pdf",
                              content="24 leave days", score=0.85, page_number=3)
        resp = self._run([result], {"query": "leave", "top_k": 3, "user_id": USER_A, "tenant_id": "t1"},
                         monkeypatch)
        assert resp["code"] == 200
        assert resp["response"]["results"][0]["page_number"] == 3
        assert resp["response"]["results"][0]["source"] == "policy.pdf"


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: ingest_file handler — page_chunks and failure handling
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestFileHandler:

    def _mock_db(self, existing=None):
        db = MagicMock()
        result_mock = MagicMock()
        result_mock.scalars.return_value.first.return_value = existing
        db.execute.return_value = result_mock
        db.add = MagicMock()
        db.commit = MagicMock()
        return db

    def test_page_chunks_forwarded_to_ingest(self):
        import asyncio
        from package.app.handlers.rag_ingest_file import IngestFileHandler
        handler = IngestFileHandler()
        page_chunks = [["Page one text.", 1], ["Page two text.", 2]]
        captured = {}

        async def mock_ingest(text, source, doc_id, user_id=None, page_chunks=None, segments=None):
            captured["page_chunks"] = page_chunks
            captured["user_id"] = user_id
            return (doc_id, 2)

        with patch("package.app.handlers.rag_ingest_file.get_sync_session") as ms, \
             patch.object(IngestFileHandler, "_create_document", return_value="doc-1"), \
             patch("package.app.handlers.rag_ingest_file.run_on_vector_loop",
                   side_effect=lambda coro, timeout=None: asyncio.run(coro)), \
             patch("package.app.handlers.rag_ingest_file.ingest_text_with_id", side_effect=mock_ingest):
            db = self._mock_db()
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            handler.process({"request": {
                "doc_id": "doc-1", "tenant_id": "t1",
                "text": "Page one text. Page two text.",
                "source": "policy.pdf", "file_type": "pdf",
                "file_size": 1024, "user_id": USER_A,
                "page_chunks": page_chunks,
            }}, "c")
        assert captured["user_id"] == USER_A
        assert captured["page_chunks"][0][1] == 1
        assert captured["page_chunks"][1][1] == 2

    def test_empty_text_is_rejected(self):
        from package.app.handlers.rag_ingest_file import IngestFileHandler
        resp = IngestFileHandler().process(
            {"request": {"text": "  ", "source": "f.pdf", "tenant_id": "t1"}}, "c")
        assert resp["code"] in (400, 422)       # rejected; never 200

    def test_missing_tenant_is_rejected_fail_closed(self, monkeypatch):
        from package.app.handlers.rag_ingest_file import IngestFileHandler
        from package.app.settings import settings
        monkeypatch.setattr(settings, "ALLOW_DEFAULT_TENANT_FALLBACK", False)
        resp = IngestFileHandler().process({"request": {"text": "hello", "source": "f.txt"}}, "c")
        assert resp["code"] == 400

    def test_ingest_failure_returns_422(self):
        from package.app.handlers.rag_ingest_file import IngestFileHandler
        handler = IngestFileHandler()

        async def failing_ingest(*a, **kw):
            raise RuntimeError("embed down")

        with patch("package.app.handlers.rag_ingest_file.get_sync_session") as ms, \
             patch("package.app.handlers.rag_ingest_file.run_on_vector_loop",
                   side_effect=lambda coro, timeout=None: __import__("asyncio").run(coro)), \
             patch("package.app.handlers.rag_ingest_file.delete_document", new=AsyncMock()), \
             patch.object(handler, "_create_document", return_value="doc-1"), \
             patch("package.app.handlers.rag_ingest_file.ingest_text_with_id",
                   side_effect=failing_ingest):
            db = self._mock_db()
            ms.return_value.__enter__ = MagicMock(return_value=db)
            ms.return_value.__exit__ = MagicMock(return_value=False)
            resp = handler.process({"request": {
                "doc_id": "doc-1", "tenant_id": "t1",
                "text": POLICY_TEXT, "source": "p.pdf",
                "file_type": "pdf", "user_id": USER_A,
            }}, "c")
        assert resp["code"] == 422


# ═══════════════════════════════════════════════════════════════════════════════
# Unit: ingest.py — page_chunks path and user_id in rows
# ═══════════════════════════════════════════════════════════════════════════════

class TestIngestManager:

    @pytest.mark.asyncio
    async def test_page_chunks_stored_with_page_number(self):
        page_chunks = [
            ("Employees get 24 leave days.", 1),
            ("Salary reviewed in January.", 2),
        ]
        inserted_rows = []
        mock_pool = AsyncMock()
        mock_conn = AsyncMock()

        async def capture(sql, rows):
            inserted_rows.extend(rows)

        mock_conn.executemany = capture
        mock_pool.acquire = MagicMock(return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        ))
        mock_pool.close = AsyncMock()

        async def fake_create_pool(**kw):
            return mock_pool

        with patch("package.app.managers.ingest.embed",
                   return_value=[[0.1] * 384, [0.2] * 384]), \
             patch("package.app.managers.ingest.get_pool", new=AsyncMock(return_value=mock_pool)):
            from package.app.managers.ingest import ingest_text_with_id
            _, count = await ingest_text_with_id(
                "combined", "policy.pdf", "doc-1",
                user_id=USER_A, page_chunks=page_chunks,
            )
        assert count == 2
        # row: (chunk_id, doc_id, source, chunk_index, content, embedding, user_id, page_number)
        assert inserted_rows[0][6] == USER_A
        assert inserted_rows[0][7] == 1
        assert inserted_rows[1][7] == 2

    @pytest.mark.asyncio
    async def test_plain_text_page_number_is_none(self):
        inserted_rows = []
        mock_pool = AsyncMock()
        mock_conn = AsyncMock()

        async def capture(sql, rows):
            inserted_rows.extend(rows)

        mock_conn.executemany = capture
        mock_pool.acquire = MagicMock(return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mock_conn),
            __aexit__=AsyncMock(return_value=False),
        ))
        mock_pool.close = AsyncMock()
        chunks = _chunk_text(POLICY_TEXT)

        async def fake_create_pool(**kw):
            return mock_pool

        with patch("package.app.managers.ingest.embed",
                   return_value=[[0.1] * 384] * len(chunks)), \
             patch("package.app.managers.ingest.get_pool", new=AsyncMock(return_value=mock_pool)):
            from package.app.managers.ingest import ingest_text_with_id
            _, count = await ingest_text_with_id(
                POLICY_TEXT, "policy.txt", "doc-2", user_id=USER_A,
            )
        assert count == len(chunks)
        assert inserted_rows[0][7] is None  # no page_number for plain text

    @pytest.mark.asyncio
    async def test_empty_text_raises(self):
        pool = MagicMock()
        pool.acquire.return_value = AsyncMock(
            __aenter__=AsyncMock(return_value=AsyncMock()), __aexit__=AsyncMock(return_value=False))
        with patch("package.app.managers.ingest.embed", return_value=[]), \
             patch("package.app.managers.ingest.get_pool", new=AsyncMock(return_value=pool)):
            from package.app.managers.ingest import ingest_text_with_id
            with pytest.raises(ValueError, match="No content"):
                await ingest_text_with_id("", "f.txt", "doc-3")
