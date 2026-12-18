"""Shared document response policy for REST and RAG services."""
from __future__ import annotations

from pathlib import PurePosixPath
from urllib.parse import quote

_INLINE_MIME_TYPES = frozenset({
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "text/plain",
    "text/markdown",
    "text/csv",
    "text/tab-separated-values",
})
_ACTIVE_OR_AMBIGUOUS_EXTENSIONS = frozenset({
    ".html", ".htm", ".xhtml", ".svg", ".xml", ".js", ".mjs", ".json",
})


def safe_document_filename(filename: str | None) -> str:
    """Return a basename without control characters or header-breaking syntax."""
    value = str(filename or "document").replace("\\", "/").rsplit("/", 1)[-1]
    value = "".join(ch for ch in value if ord(ch) >= 32 and ord(ch) != 127)
    return value[:255] or "document"


def document_content_disposition(filename: str | None, mime_type: str | None) -> str:
    """Use inline only for safe formats browsers normally preview natively."""
    safe_name = safe_document_filename(filename)
    extension = PurePosixPath(safe_name).suffix.casefold()
    normalized_mime = str(mime_type or "application/octet-stream").split(";", 1)[0].strip().casefold()
    if extension in _ACTIVE_OR_AMBIGUOUS_EXTENSIONS:
        return "attachment"
    return "inline" if normalized_mime in _INLINE_MIME_TYPES else "attachment"


def content_disposition_header(disposition: str, filename: str | None) -> str:
    """Build a safe RFC 6266 header, including a UTF-8 filename parameter."""
    mode = "inline" if disposition == "inline" else "attachment"
    safe_name = safe_document_filename(filename)
    ascii_name = "".join(
        ch for ch in safe_name
        if 32 <= ord(ch) < 127 and ch not in '\"\\;'
    )[:180] or "document"
    return f"{mode}; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(safe_name, safe='')}"
