"""Short-lived HMAC links for opening PostgreSQL-backed document files."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

from package.app.settings import settings

TOKEN_TTL_SECONDS = 300


def issue_document_file_token(
    *, doc_id: str, tenant_id: str, user_id: str, user_role: str,
) -> str:
    payload = {
        "doc_id": str(doc_id),
        "tenant_id": str(tenant_id),
        "user_id": str(user_id),
        "user_role": str(user_role).upper(),
        "expires_at": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    signature = hmac.new(
        settings.INTERNAL_SECRET.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
    ).hexdigest()
    return f"{encoded}.{signature}"


def verify_document_file_token(token: str) -> dict[str, Any] | None:
    try:
        encoded, supplied_signature = token.split(".", 1)
        expected_signature = hmac.new(
            settings.INTERNAL_SECRET.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(supplied_signature, expected_signature):
            return None
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        if not isinstance(payload, dict):
            return None
        if not all(payload.get(key) for key in ("doc_id", "tenant_id", "user_id", "expires_at")):
            return None
        expires_at = int(payload["expires_at"])
        now = int(time.time())
        if expires_at <= now or expires_at > now + TOKEN_TTL_SECONDS + 5:
            return None
        return payload
    except (ValueError, TypeError, KeyError, UnicodeError, json.JSONDecodeError):
        return None
