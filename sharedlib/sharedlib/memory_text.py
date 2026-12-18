"""Canonical text helpers for saved-memory duplicate detection and relevance."""
from __future__ import annotations

import re
import unicodedata

_TRAILING_PUNCT = " .,;:!?\u2026\u3002"
_WORD_RE = re.compile(r"[^\W_]{3,}", re.UNICODE)
_SENSITIVE_MEMORY_PATTERNS = (
    re.compile(r"\b(?:password|passcode|api[_ -]?key|access[_ -]?token|refresh[_ -]?token|secret[_ -]?key)\b", re.I),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", re.I),
    re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{16,}\b", re.I),
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    re.compile(r"(?<!\d)(?:\d[ -]?){8,18}\d(?!\d)"),
    re.compile(r"\b\d{12}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I),
    re.compile(r"\b[A-Z]{1,2}\d{6,9}\b", re.I),
    re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d{3,12}\b"),  # ABC-123 style ids; case-sensitive, 3+ digits
    re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.I),
    re.compile(r"\b(?:ticket|issue|file|message|thread|event|record|user|account|email)\s+id\s*[:=#]\s*[A-Za-z0-9._:-]{2,}\b", re.I),
    re.compile(r"(?<!\w)#\d{3,}\b"),
    re.compile(r"\b(?=[A-Za-z0-9_-]{20,}\b)(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b"),
    re.compile(r"^\s*[\[{]", re.M),
    re.compile(r"^\s*(?:from|to|cc|bcc|subject|date|message-id|received|content-type):", re.I | re.M),
    re.compile(r"\b(?:forwarded message|original message|email body|email content)\b", re.I),
    re.compile(r"[\"'](?:payload|raw_response|provider_response|body|message_body|raw_data)[\"']\s*:", re.I),
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "are", "was",
    "were", "will", "would", "can", "could", "should", "you", "your", "his", "her",
    "they", "them", "their", "our", "not", "but", "any", "all", "what", "when", "how",
    "please", "show", "give", "get", "make", "user", "prefers", "likes",
})


def memory_text_is_safe(value: object) -> bool:
    """Reject credentials, personal identifiers, opaque entity references and payloads."""
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        return False
    return not any(pattern.search(value) for pattern in _SENSITIVE_MEMORY_PATTERNS)


def canonical_memory_key(value: str) -> str:
    """Normalize text for exact, formatting-insensitive memory comparisons.

    NFKC, casefold, whitespace collapse and trailing sentence punctuation only.
    Symbols that can change meaning ('C#' vs 'C', '100%' vs '100', closing brackets)
    are deliberately kept.
    """
    if not isinstance(value, str):
        return ""
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return normalized.strip(_TRAILING_PUNCT)


def memory_terms(value: str) -> frozenset[str]:
    """Content words (>=3 chars, stopwords removed, crude plural fold) for ranking."""
    terms = set()
    for word in _WORD_RE.findall(unicodedata.normalize("NFKC", str(value or "")).casefold()):
        if word in _STOPWORDS:
            continue
        terms.add(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return frozenset(terms)


def memory_content_hash(value: str) -> str:
    """Return a stable SHA-256 digest of the canonical fact text."""
    import hashlib

    return hashlib.sha256(canonical_memory_key(value).encode("utf-8")).hexdigest()


def memory_source_reference(value: object) -> dict:
    """Keep bounded provenance metadata without retaining source content or payloads."""
    if not isinstance(value, dict):
        return {"kind": "unattributed"}
    allowed = {
        "kind", "authority", "source", "session_id", "message_id", "message_ids",
        "source_id", "source_type", "subject", "predicate", "tool_id", "deleted_by", "deleted_at",
        "explicit_user_request",
    }
    cleaned = {}
    for key in allowed:
        item = value.get(key)
        if item is None:
            continue
        if key == "message_ids" and isinstance(item, (list, tuple)):
            cleaned[key] = [str(part)[:64] for part in item[:10] if part is not None]
        elif isinstance(item, (str, int, float, bool)):
            cleaned[key] = str(item)[:128] if isinstance(item, str) else item
    cleaned.setdefault("kind", "unattributed")
    return cleaned


def memory_subject_predicate(value: str, source_reference: dict | None = None) -> tuple[str, str] | None:
    """Return a conservative subject/predicate pair for explicit simple statements."""
    import re

    reference = memory_source_reference(source_reference or {})
    subject = canonical_memory_key(str(reference.get("subject") or ""))
    predicate = canonical_memory_key(str(reference.get("predicate") or ""))
    predicate_aliases = {
        "work at": "works at", "work as": "works as", "work for": "works for",
        "live in": "lives in", "based in": "is based in", "located in": "is located in",
        "am based in": "is based in", "are based in": "is based in",
        "am located in": "is located in", "are located in": "is located in",
    }
    predicate = predicate_aliases.get(predicate, predicate)
    if subject and predicate:
        return subject, predicate

    normalized = canonical_memory_key(value)
    patterns = (
        ("works as", "works as"), ("work as", "works as"),
        ("works at", "works at"), ("work at", "works at"),
        ("works for", "works for"), ("work for", "works for"),
        ("lives in", "lives in"), ("live in", "lives in"),
        ("is based in", "is based in"), ("am based in", "is based in"),
        ("are based in", "is based in"),
        ("is located in", "is located in"), ("am located in", "is located in"),
        ("are located in", "is located in"),
        ("prefers", "prefers"), ("prefer", "prefer"),
        ("likes", "likes"), ("like", "like"), ("uses", "uses"), ("use", "use"),
        ("owns", "owns"), ("own", "own"), ("studies", "studies"),
        ("study", "study"), ("speaks", "speaks"), ("speak", "speak"),
        ("manages", "manages"), ("manage", "manage"), ("leads", "leads"),
        ("lead", "lead"), ("develops", "develops"), ("develop", "develop"),
        ("has", "has"), ("have", "have"), ("is", "is"), ("am", "am"),
        ("are", "are"),
    )
    for candidate, canonical_predicate in patterns:
        match = re.match(rf"^(.{{1,80}}?)\s+{re.escape(candidate)}\b", normalized)
        if not match:
            continue
        raw_subject = match.group(1).strip()
        if raw_subject in {"i", "me", "my", "mine", "myself", "user", "the user"}:
            raw_subject = "user"
        elif raw_subject.startswith("my "):
            raw_subject = "user"
        return canonical_memory_key(raw_subject), canonical_memory_key(canonical_predicate)
    return None


_SINGLE_VALUE_PREDICATES = frozenset({
    "works at", "works as", "works for", "lives in", "is based in", "is located in",
})


def memory_fact_is_exact_duplicate(left: str, right: str) -> bool:
    """Return whether two fact strings are exact canonical/hash duplicates."""
    return canonical_memory_key(left) == canonical_memory_key(right) or memory_content_hash(left) == memory_content_hash(right)


def memory_can_supersede_single_valued(
    existing_text: str,
    incoming_text: str,
    *,
    existing_reference: dict | None = None,
    incoming_reference: dict | None = None,
    cosine_similarity: float = 0.0,
) -> bool:
    """Allow semantic supersession only for explicitly single-valued predicates."""
    try:
        similarity = float(cosine_similarity)
    except (TypeError, ValueError, OverflowError):
        return False
    if similarity < 0.92:
        return False
    existing_pair = memory_subject_predicate(existing_text, existing_reference)
    incoming_pair = memory_subject_predicate(incoming_text, incoming_reference)
    return bool(
        existing_pair
        and incoming_pair
        and existing_pair == incoming_pair
        and existing_pair[1] in _SINGLE_VALUE_PREDICATES
    )


def memory_authority(source: str, source_reference: dict | None = None) -> int:
    """Order fact sources from explicit user correction to single inference."""
    reference = memory_source_reference(source_reference or {})
    if str(source or "").lower() == "user":
        return 5
    authority = str(reference.get("authority") or "single_inference").lower()
    return {
        "explicit_user_correction": 5,
        "user_source": 5,
        "direct_user_statement": 4,
        "provider_verified": 3,
        "corroborated_inference": 2,
        "single_inference": 1,
    }.get(authority, 1)


def memory_idempotency_key(tenant_id: str, user_id: str, content_hash: str, source_reference: dict | None = None) -> str:
    """Derive a stable, scoped idempotency key from content and provenance identifiers."""
    import hashlib
    import json

    reference = memory_source_reference(source_reference or {})
    identity = {
        "tenant_id": str(tenant_id),
        "user_id": str(user_id),
        "content_hash": str(content_hash),
        "kind": reference.get("kind"),
        "source_id": reference.get("source_id"),
        "session_id": reference.get("session_id"),
        "message_id": reference.get("message_id"),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def memory_importance_inputs(
    *, explicit_save: bool = False, confidence: float = 0.5, repetition: int = 1,
    recency: float = 1.0, use_count: int = 0,
) -> tuple[dict, float]:
    """Persist the bounded inputs and a deterministic 0..1 importance score."""
    confidence_value = min(1.0, max(0.0, float(confidence)))
    repetition_value = min(20, max(1, int(repetition)))
    recency_value = min(1.0, max(0.0, float(recency)))
    use_value = min(20, max(0, int(use_count)))
    inputs = {
        "explicit_save": bool(explicit_save),
        "confidence": confidence_value,
        "repetition": repetition_value,
        "recency": recency_value,
        "use_count": use_value,
    }
    score = (
        (0.25 if explicit_save else 0.0)
        + 0.35 * confidence_value
        + 0.15 * min(1.0, repetition_value / 5.0)
        + 0.15 * recency_value
        + 0.10 * min(1.0, use_value / 5.0)
    )
    return inputs, min(1.0, max(0.0, score))


def memory_cosine_similarity(left: object, right: object) -> float:
    """Return cosine similarity for two finite, equal-length numeric vectors."""
    import math

    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)) or len(left) != len(right) or not left:
        return 0.0
    try:
        a = [float(value) for value in left]
        b = [float(value) for value in right]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not all(math.isfinite(value) for value in a + b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def memory_similarity_tier(score: float) -> str | None:
    """Classify semantic candidate similarity without making a merge decision."""
    value = float(score)
    if value >= 0.92:
        return "strong"
    if value >= 0.84:
        return "compare"
    return None


def configure_memory_statement_timeout(db: object, timeout_ms: int = 1500) -> None:
    """Bound PostgreSQL work that may outlive an asyncio retrieval deadline."""
    from sqlalchemy import text

    try:
        milliseconds = min(3000, max(100, int(timeout_ms)))
    except (TypeError, ValueError, OverflowError):
        milliseconds = 1500
    db.execute(
        text("SELECT set_config('statement_timeout', :timeout, true)"),
        {"timeout": f"{milliseconds}ms"},
    )
