"""
rag/handlers/rag_handlers.py
Registry — imports all BaseHandler subclasses.
"""
from package.app.handlers.rag_ingest import IngestTextHandler              # noqa: F401
from package.app.handlers.rag_ingest_file import IngestFileHandler          # noqa: F401
from package.app.handlers.rag_search import SearchHandler                  # noqa: F401
from package.app.handlers.rag_embedding import EmbedTextsHandler           # noqa: F401
from package.app.handlers.rag_document_get_all import DocumentGetAllHandler # noqa: F401
from package.app.handlers.rag_document_delete import DocumentDeleteHandler  # noqa: F401
from package.app.handlers.rag_document_context import DocumentContextHandler # noqa: F401
from package.app.handlers.rag_document_publish import DocumentPublishHandler # noqa: F401
from package.app.handlers.rag_document_mentions import FindDocumentsMentioningHandler # noqa: F401
from package.app.handlers.rag_document_update import DocumentUpdateTextHandler # noqa: F401
from package.app.handlers.rag_document_view_url import DocumentViewUrlHandler # noqa: F401
