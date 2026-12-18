"""Hybrid, fail-safe router for reducing planner-visible plugin tools.

The router only selects from the already-authorized capability IDs supplied by
``agent_loop``. It never executes provider operations, changes permissions, or
replaces the planner. All settings are optional at import time so an incomplete
Release-owner settings merge keeps routing disabled.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

from package.app.agent.capability_catalog import Capability, CapabilityCatalog
from package.app.settings import settings

logger = logging.getLogger(__name__)

ROUTER_REQUEST_MORE_TOOLS = "router__request_more_tools"

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_EMAIL_ADDRESS_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_TYPED_RESOURCE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9_]{1,15}-\d+\b")
_STOP_WORDS = frozenset({
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "do", "does", "for", "from", "get", "give", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "please", "show", "some", "tell", "the",
    "to", "what", "when", "where", "which", "who", "with", "would", "you",
})
# Generic operation verbs only; this does not encode provider/tool mappings.
# A domain-only fallback defaults to READ capabilities unless the user clearly
# requests a mutation, after which normal dependency/confirmation gates still apply.
# Normalize common write-action wording to the CRUD operation declared by each
# capability. Exact-only verb checks missed gerunds/past tense ("sending",
# "created", "updated") and common phrasing ("compose", "modify", "reschedule").
# These aliases affect routing only; they do not authorize or execute a mutation.
_MUTATION_QUERY_ALIASES = {
    # Create-like operations.
    "add": "create", "adding": "create", "added": "create",
    "attach": "create", "attaching": "create", "attached": "create",
    "book": "create", "booking": "create", "booked": "create",
    "comment": "create", "commenting": "create", "commented": "create",
    "compose": "create", "composing": "create", "composed": "create",
    "copy": "create", "copying": "create", "copied": "create",
    "create": "create", "creating": "create", "created": "create",
    "draft": "create", "drafting": "create", "drafted": "create",
    "forward": "create", "forwarding": "create", "forwarded": "create",
    "grant": "create", "granting": "create", "granted": "create",
    "invite": "create", "inviting": "create", "invited": "create",
    "post": "create", "posting": "create", "posted": "create",
    # Publishing/archiving commonly changes visibility or state of an existing resource;
    # live capability metadata below can refine this when a provider declares otherwise.
    "publish": "update", "publishing": "update", "published": "update",
    "reply": "create", "replying": "create", "replied": "create",
    "schedule": "create", "scheduling": "create", "scheduled": "create",
    "send": "create", "sending": "create", "sent": "create",
    "share": "create", "sharing": "create", "shared": "create",
    "upload": "create", "uploading": "create", "uploaded": "create",
    "write": "create", "writing": "create", "written": "create",
    # Update-like operations.
    "assign": "update", "assigning": "update", "assigned": "update",
    "change": "update", "changing": "update", "changed": "update",
    "close": "update", "closing": "update", "closed": "update",
    "edit": "update", "editing": "update", "edited": "update",
    "label": "update", "labeling": "update", "labelled": "update", "labeled": "update",
    "mark": "update", "marking": "update", "marked": "update",
    "modify": "update", "modifying": "update", "modified": "update",
    "move": "update", "moving": "update", "moved": "update",
    "rename": "update", "renaming": "update", "renamed": "update",
    "reschedule": "update", "rescheduling": "update", "rescheduled": "update",
    "set": "update", "setting": "update", "star": "update", "starring": "update", "starred": "update",
    "transition": "update", "transitioning": "update", "transitioned": "update",
    "update": "update", "updating": "update", "updated": "update",
    "approve": "update", "approving": "update", "approved": "update",
    "unassign": "update", "unassigning": "update", "unassigned": "update",
    "reassign": "update", "reassigning": "update", "reassigned": "update",
    "reject": "update", "rejecting": "update", "rejected": "update",
    # Delete-like operations.
    "archive": "update", "archiving": "update", "archived": "update",
    "cancel": "delete", "cancelling": "delete", "canceling": "delete", "cancelled": "delete", "canceled": "delete",
    "delete": "delete", "deleting": "delete", "deleted": "delete",
    "remove": "delete", "removing": "delete", "removed": "delete",
    "revoke": "delete", "revoking": "delete", "revoked": "delete",
    "trash": "delete", "trashing": "delete", "trashed": "delete",
}
_MUTATION_INTENT_TOKENS = frozenset(_MUTATION_QUERY_ALIASES) | frozenset({"create", "update", "delete"})
_AMBIGUOUS_MUTATION_NOUNS = frozenset({"draft", "comment", "post", "reply", "forward", "label", "star", "invite", "share", "write", "schedule", "book"})
# Unambiguous change verbs can establish UPDATE intent even when a user names
# the target by its display title (which cannot match internal schema tokens).
# Keep this language-level set narrow; capability availability is still checked
# against the scoped live catalog below.
_EXPLICIT_UPDATE_VERBS = frozenset({
    "assign", "change", "close", "edit", "mark", "modify", "move",
    "rename", "reschedule", "set", "transition", "update", "unassign",
    "reassign",
})
_READ_INTENT_TOKENS = frozenset({
    "find", "finding", "fetch", "fetching", "get", "getting", "inspect",
    "inspecting", "list", "listing", "look", "looking", "open", "opening",
    "read", "reading", "retrieve", "retrieving", "search", "searching",
    "show", "showing", "view", "viewing",
})
_MUTATION_TOKEN_LEMMAS = {
    "adding": "add", "added": "add", "attaching": "attach", "attached": "attach",
    "booking": "book", "booked": "book", "commenting": "comment", "commented": "comment",
    "composing": "compose", "composed": "compose", "copying": "copy", "copied": "copy",
    "creating": "create", "created": "create",
    "drafting": "draft", "drafted": "draft", "forwarding": "forward", "forwarded": "forward",
    "granting": "grant", "granted": "grant", "inviting": "invite", "invited": "invite",
    "posting": "post", "posted": "post", "publishing": "publish", "published": "publish",
    "replying": "reply", "replied": "reply", "scheduling": "schedule", "scheduled": "schedule",
    "sending": "send", "sent": "send", "sharing": "share", "shared": "share",
    "uploading": "upload", "uploaded": "upload", "writing": "write", "written": "write",
    "assigning": "assign", "assigned": "assign", "changing": "change", "changed": "change",
    "closing": "close", "closed": "close", "editing": "edit", "edited": "edit",
    "labeling": "label", "labelled": "label", "labeled": "label", "marking": "mark", "marked": "mark",
    "modifying": "modify", "modified": "modify", "moving": "move", "moved": "move",
    "renaming": "rename", "renamed": "rename", "rescheduling": "reschedule", "rescheduled": "reschedule",
    "setting": "set", "starring": "star", "starred": "star", "transitioning": "transition",
    "transitioned": "transition", "updating": "update", "updated": "update",
    "approving": "approve", "approved": "approve", "rejecting": "reject", "rejected": "reject",
    "unassign": "assign", "unassigning": "assign", "unassigned": "assign",
    "reassign": "assign", "reassigning": "assign", "reassigned": "assign",
    "archiving": "archive", "archived": "archive", "cancelling": "cancel", "canceling": "cancel",
    "cancelled": "cancel", "canceled": "cancel", "deleting": "delete", "deleted": "delete",
    "removing": "remove", "removed": "remove", "revoking": "revoke", "revoked": "revoke",
    "trashing": "trash", "trashed": "trash",
}

_RESULT_REFERENCE_RE = re.compile(
    r"\b(the\s+(?:first|second|third|last|\d+th?)\s+one|"
    r"that\s+(?:email|message|file|issue|event|one|result)|"
    r"same\s+(?:issue|email|file|event|thing)|those|these|above|"
    r"previous\s+(?:one|result|email|message|file|issue|event)|"
    r"earlier\s+(?:one|result|email|message|file|issue|event))\b",
    re.IGNORECASE,
)
_SHORT_PRONOUN_RE = re.compile(r"\b(it|them|that|this)\b", re.IGNORECASE)
_ACTION_FOLLOWUP_RE = re.compile(
    r"\b(yes|yeah|yep|confirm|approve|approved|execute|proceed|go\s+ahead|"
    r"do\s+it|send\s+it|delete\s+it|update\s+it|change\s+it|cancel\s+(?:it|that|this)|"
    r"that\s+action|this\s+action)\b",
    re.IGNORECASE,
)
_CONTINUE_RE = re.compile(r"\b(more|next|continue|keep\s+going|another\s+page|show\s+more)\b", re.IGNORECASE)

# Description embeddings are process-local and deliberately bounded. The key
# includes the capability's routing text/schema so hot registry changes invalidate it.
_DESCRIPTION_VECTOR_CACHE: "OrderedDict[str, list[float]]" = OrderedDict()
_DESCRIPTION_VECTOR_CACHE_MAX = 100

# Reuse identical medium-confidence routing decisions briefly. The cache stores
# only opaque capability IDs and token counts; its key is a digest of the scoped
# request/candidate metadata, never raw user text.
_CLASSIFIER_DECISION_CACHE: "OrderedDict[str, tuple[float, tuple[str, ...], int | None, int | None]]" = OrderedDict()
_CLASSIFIER_DECISION_CACHE_MAX = 256
_CLASSIFIER_DECISION_CACHE_TTL_SECONDS = 120.0

# RAG performs CPU-bound inference behind a single-worker lock and the shared
# embedding client has a strict three-second RPC timeout. A cold-cache batch of
# 32 capability descriptions exceeded that limit on the target small instance.
# The 8-description cold-cache batch still exceeded the embedding client's
# three-second per-RPC deadline on the supplied deployment logs. Keep the
# batch to two descriptions. The rest of the eligible catalog is ranked
# lexically; successful vectors are retained in the bounded process cache.
_SEMANTIC_CANDIDATE_POOL_MAX = 2
_SEMANTIC_DOMAIN_SEEDS = 1


@dataclass(frozen=True, slots=True)
class ToolRoutingResult:
    selected_tool_ids: set[str]
    confidence: float
    score_margin: float
    method: Literal["hybrid", "lexical", "classifier", "fail_open", "sticky_only", "none"]
    reason: str
    semantic_available: bool = False
    classifier_prompt_tokens: int | None = None
    classifier_completion_tokens: int | None = None
    classifier_cache_hit: bool = False


def router_mode() -> str:
    """Return the effective mode; a missing/false master flag always means off."""
    if not bool(getattr(settings, "TOOL_ROUTER_ENABLED", False)):
        return "off"
    mode = str(getattr(settings, "TOOL_ROUTER_MODE", "off") or "off").strip().lower()
    return mode if mode in {"off", "shadow", "enforce"} else "off"


def build_request_more_tools_spec() -> tuple[dict[str, Any], Any]:
    """Build the one-shot expansion control locally, without changing tool_schemas.py."""
    from package.app.agent.tool_schemas import KIND_CONTROL, ToolSpec

    schema = {
        "type": "function",
        "function": {
            "name": ROUTER_REQUEST_MORE_TOOLS,
            "description": (
                "Request the remaining tools that are already authorized and connected for this turn "
                "because the currently supplied shortlist is insufficient. This does not execute a provider action."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Briefly explain which capability or type of operation is missing.",
                    },
                },
                "required": ["reason"],
            },
        },
    }
    spec = ToolSpec(
        fn_name=ROUTER_REQUEST_MORE_TOOLS,
        kind=KIND_CONTROL,
        category="UTILITY",
        tool=ROUTER_REQUEST_MORE_TOOLS,
    )
    return schema, spec


def user_message_text(value: Any) -> str:
    """Extract text-only content; never stringify multimodal payloads into router input."""
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, list):
        return ""
    parts: list[str] = []
    for item in value:
        if isinstance(item, str):
            if item.strip():
                parts.append(item.strip())
        elif isinstance(item, dict) and str(item.get("type") or "").lower() in {"text", "input_text"}:
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return "\n".join(parts)


def is_followup_message(query: str) -> bool:
    text = str(query or "").strip()
    if not text:
        return False
    word_count = len(_TOKEN_RE.findall(_normalise(text)))
    short_pronoun_reference = word_count <= 6 and bool(_SHORT_PRONOUN_RE.search(text))
    short_continuation = word_count <= 4 and bool(_CONTINUE_RE.search(text))
    return bool(
        _RESULT_REFERENCE_RE.search(text) or short_pronoun_reference or short_continuation
        or (word_count <= 4 and _ACTION_FOLLOWUP_RE.search(text))
    )


def recent_user_context(state: dict[str, Any], query: str, *, max_chars: int = 900) -> str:
    """Return bounded recent turns for explicit or conversationally clear follow-ups.

    Short replies such as "from calendar" or "details of that event" are not
    necessarily pronouns/yes-no confirmations. When the preceding assistant
    message is itself asking a clarification question, retain that exchange so
    routing can resolve the user's answer without carrying unrelated old topics.
    """
    messages = state.get("messages") or []
    current = str(query or "").strip()
    entries: list[tuple[str, str]] = []
    for message in messages:
        role = ""
        content = getattr(message, "content", None)
        if isinstance(message, dict):
            role = str(message.get("role") or "").strip().lower()
            content = message.get("content")
        else:
            message_type = str(getattr(message, "type", "") or "").lower()
            role = "user" if message_type in {"human", "user"} else "assistant" if message_type in {"ai", "assistant"} else ""
        if role in {"human", "user"}:
            role = "user"
        elif role in {"ai", "assistant"}:
            role = "assistant"
        else:
            continue
        value = user_message_text(content)
        if value:
            entries.append((role, value))

    if not entries:
        return ""
    current_index = len(entries) - 1
    if entries[current_index][0] == "user" and entries[current_index][1] == current:
        prior = entries[:current_index]
    else:
        prior = entries
    if not prior:
        return ""

    latest_assistant = next(
        (value for role, value in reversed(prior) if role == "assistant"), ""
    )
    word_count = len(_TOKEN_RE.findall(_normalise(current)))
    clarification_prompt = bool(
        latest_assistant
        and ("?" in latest_assistant or re.search(
            r"\b(?:could you|would you|please provide|let me know|which one|what would you like|"
            r"can you clarify|do you mean)\b",
            latest_assistant, re.IGNORECASE,
        ))
    )
    contextual_short_reply = word_count <= 9 and clarification_prompt
    if not is_followup_message(current) and not contextual_short_reply:
        return ""

    selected: list[str] = []
    user_count = 0
    assistant_count = 0
    for role, value in reversed(prior):
        if role == "user":
            if user_count >= 2:
                continue
            selected.append("user: " + value[:260])
            user_count += 1
        elif assistant_count < 1 and clarification_prompt:
            selected.append("assistant clarification: " + value[:300])
            assistant_count += 1
        if user_count >= 2 and (assistant_count or not clarification_prompt):
            break
    selected.reverse()
    return "\n".join(selected)[-max_chars:]


def derive_sticky_tool_ids(
    state: dict[str, Any], query: str, eligible_tool_ids: set[str],
) -> set[str]:
    """Derive session-local follow-up tool IDs; never widens the eligible set."""
    eligible = {str(value) for value in eligible_tool_ids}
    sticky: set[str] = set()
    text = str(query or "").strip()
    if not text:
        return sticky

    memory = state.get("memory") if isinstance(state.get("memory"), dict) else {}
    ledger = [row for row in (memory.get("call_ledger") or []) if isinstance(row, dict)]

    # Pagination continuation is accepted only from the currently active pending state.
    if _CONTINUE_RE.search(text):
        try:
            from package.app.agent.pending_state import continuable_ledger_entries

            current_turn = int(memory.get("turn_id") or 0) + 1
            for row in continuable_ledger_entries(memory, current_turn):
                tool_id = str(row.get("tool_id") or "")
                if tool_id in eligible:
                    sticky.add(tool_id)
        except Exception:
            logger.debug("tool_router_sticky_pagination_unavailable", exc_info=True)

    # Explicit references to recent results keep only the newest few non-superseded tools.
    # A bare action confirmation such as "yes send it" must not drag unrelated
    # result tools into the shortlist; its originating tool is recovered below
    # from the scoped pending/approved action record.
    explicit_result_reference = bool(_RESULT_REFERENCE_RE.search(text))
    short_pronoun_reference = len(_TOKEN_RE.findall(_normalise(text))) <= 6 and bool(_SHORT_PRONOUN_RE.search(text))
    action_followup = bool(_ACTION_FOLLOWUP_RE.search(text))
    if explicit_result_reference or (short_pronoun_reference and not action_followup):
        for row in reversed(ledger):
            if row.get("superseded"):
                continue
            tool_id = str(row.get("tool_id") or "")
            if tool_id in eligible:
                sticky.add(tool_id)
            if len(sticky) >= 4:
                break

    # Pending/approved action tools are sticky only when the message is clearly about
    # the action lifecycle. PendingAction parsing enforces user/tenant/session scope.
    if _ACTION_FOLLOWUP_RE.search(text):
        try:
            from package.app.agent.confirmation_engine import PendingAction

            identity = (
                str(state.get("tenant_id") or ""),
                str(state.get("user_id") or ""),
                str(state.get("session_id") or ""),
            )
            for collection, expected in (("pending_actions", "pending"), ("approved_actions", "approved")):
                for raw in state.get(collection) or []:
                    try:
                        action = PendingAction.from_dict(raw)
                    except (TypeError, ValueError):
                        continue
                    if (action.tenant_id, action.user_id, action.session_id) != identity:
                        continue
                    if action.status != expected or action.expires_at <= time.time():
                        continue
                    tool_id = str(action.tool_id or "")
                    if tool_id in eligible:
                        sticky.add(tool_id)
        except Exception:
            logger.debug("tool_router_sticky_action_state_unavailable", exc_info=True)

    return sticky & eligible


def _normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())


def _canonical_token(token: str) -> str:
    """Apply conservative English plural normalization for schema matching."""
    value = str(token or "").casefold()
    if len(value) > 4 and value.endswith("ies"):
        return value[:-3] + "y"
    if (
        len(value) > 3
        and value.endswith("s")
        and not value.endswith(("ss", "us", "is"))
        and value not in {"news", "series", "species"}
    ):
        return value[:-1]
    return value


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for raw in _TOKEN_RE.findall(_normalise(text)):
        if len(raw) <= 1:
            continue
        canonical = _canonical_token(raw)
        if len(canonical) > 1 and canonical not in _STOP_WORDS:
            result.add(canonical)
    return result


def _word_tokens(text: str) -> set[str]:
    """Return normalized words without stop-word removal for schema parameter matching."""
    return {
        _canonical_token(raw)
        for raw in _TOKEN_RE.findall(_normalise(text))
        if len(raw) > 1
    }


def _domain_is_source_reference(
    clause: str, domain: str, vocabulary: set[str], term_plugins: dict[str, set[str]],
) -> bool:
    """Identify a plugin mentioned as the source/context of a requested mutation.

    The rule is relational rather than provider-specific: a CRUD verb must occur
    before a source connector ("based on", "from", "using", etc.), and a
    distinctive live-catalog term for this domain must occur after it.
    """
    text = str(clause or "")
    relation = re.search(
        r"\b(?:based\s+on|derived\s+from|according\s+to|referencing|from|regarding|about)\b",
        text, flags=re.IGNORECASE,
    )
    if relation is None:
        return False
    words_before = [
        _canonical_token(match.group(0).casefold())
        for match in _TOKEN_RE.finditer(text[:relation.start()])
    ]
    if not any(
        token in _MUTATION_QUERY_ALIASES and token not in _AMBIGUOUS_MUTATION_NOUNS
        for token in words_before
    ):
        return False
    domain_terms = _tokens(domain) | {
        token for token in vocabulary
        if len(term_plugins.get(token, set())) == 1
    }
    return any(
        _canonical_token(match.group(0).casefold()) in domain_terms
        for match in _TOKEN_RE.finditer(text[relation.end():])
    )


def _routing_query_tokens(query: str, capabilities: list[Capability]) -> set[str]:
    """Build query tokens after removing opaque addresses and using live schema metadata."""
    # The local parts and domains of email addresses are identifiers, not intent.
    # Keeping tokens such as "com"/"example" can falsely activate unrelated plugins.
    cleaned_query = _EMAIL_ADDRESS_RE.sub(" ", str(query or ""))
    query_words = _word_tokens(cleaned_query)
    result = _tokens(cleaned_query)
    # Common resource synonyms are vocabulary normalization, not plugin mappings.
    if query_words & {"ticket", "tickets"}:
        result.add("issue")
    if query_words & {"mail", "mails"}:
        result.add("email")
    if query_words & {"document", "documents", "doc", "docs"}:
        # Users commonly call Drive files "documents" or "docs". Keep this a
        # resource synonym only; the CRUD verb and live capability metadata are
        # still required before a plugin domain can be selected.
        result.add("file")
    if query_words & _READ_INTENT_TOKENS:
        result.add("intent:read")
    if _TYPED_RESOURCE_KEY_RE.search(cleaned_query):
        result.add("typedref:key")
    # Normalize inflections to the actual action verb rather than collapsing all
    # create-like verbs to "create". This keeps "send email + update Jira" from
    # making every CREATE capability in every detected domain look equally relevant.
    result.update(
        lemma for token in tuple(result)
        if (lemma := _MUTATION_TOKEN_LEMMAS.get(token))
    )
    parameter_words: set[str] = set()
    additive_verbs = {"add", "adding", "added", "remove", "removing", "removed"}
    for capability in capabilities:
        for parameter_name in (capability.parameters or {}):
            parameter_words.update(_word_tokens(str(parameter_name)))
    # Prefix markers so e.g. "from"/"to" match a schema parameter but do not
    # accidentally match every prose description containing the same preposition.
    result.update(f"param:{word}" for word in query_words & parameter_words if word in _STOP_WORDS)

    # Keep compound CRUD intents scoped to their own clause/domain. This avoids
    # making an email CREATE verb activate an email UPDATE tool merely because a
    # separate Jira UPDATE appears in the same request. Markers are routing hints
    # only; they never affect permissions, capability schemas, or execution.
    vocabularies, term_plugins = _domain_vocabularies(capabilities)
    clauses = [
        part.strip() for part in re.split(r"\b(?:and then|and|then|also)\b|[;\n]+", cleaned_query, flags=re.IGNORECASE)
        if part.strip()
    ]
    for clause in clauses:
        clause_words = _word_tokens(clause)
        clause_tokens = _tokens(clause)
        if clause_words & {"ticket", "tickets"}:
            clause_tokens.add("issue")
        if clause_words & {"mail", "mails"}:
            clause_tokens.add("email")
        if clause_words & {"document", "documents", "doc", "docs"}:
            clause_tokens.add("file")
        if clause_words & _READ_INTENT_TOKENS:
            clause_tokens.add("intent:read")
        if _TYPED_RESOURCE_KEY_RE.search(clause):
            clause_tokens.add("typedref:key")
        clause_tokens.update(
            lemma for token in tuple(clause_tokens)
            if (lemma := _MUTATION_TOKEN_LEMMAS.get(token))
        )
        for domain, vocabulary in vocabularies.items():
            explicit_domain = bool(clause_tokens & _tokens(domain))
            distinctive = {
                token for token in clause_tokens & vocabulary
                if len(term_plugins.get(token, set())) == 1
            }
            typed_key_domain = "typedref:key" in clause_tokens and any(
                cap.plugin == domain
                and str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
                and any(str(name).endswith("_key") for name in (cap.entity_params or {}))
                for cap in capabilities
            )
            if not (explicit_domain or distinctive or typed_key_domain):
                continue
            domain_tokens = set(clause_tokens)
            if _domain_is_source_reference(clause, domain, vocabulary, term_plugins):
                # In a compound request such as "create a Calendar event based
                # on high-priority Jira tickets", Jira is the READ source and
                # Calendar is the mutation destination. Do not spread the global
                # CREATE verb into the source plugin's CRUD candidate set.
                domain_tokens.add("intent:read")
                result.add(f"domainread:{domain}")
                continue
            if clause_words & additive_verbs and any(
                cap.plugin == domain
                and str(cap.category or "").upper() == "WRITE"
                and str(cap.operation_kind or "").lower() == "update"
                and _action_field_phrase_match(
                    cap,
                    {token for token in clause_tokens if token in {"add", "adding", "added", "remove", "removing", "removed"}},
                    clause_words,
                )
                for cap in capabilities
            ):
                domain_tokens.add("intent:update")
            kinds = _requested_operation_kinds_from_tokens(domain_tokens, capabilities, domain)
            result.update(f"domainop:{domain}:{kind}" for kind in kinds)
            clause_aliases = {token for token in clause_tokens if token in _MUTATION_QUERY_ALIASES}
            strong_clause_verbs = clause_aliases - _AMBIGUOUS_MUTATION_NOUNS
            if strong_clause_verbs:
                clause_aliases.difference_update(_AMBIGUOUS_MUTATION_NOUNS)
            result.update(f"domainverb:{domain}:{verb}" for verb in clause_aliases)
    return result


def _action_field_phrase_match(
    capability: Capability, action_verbs: set[str], query_words: set[str],
) -> bool:
    """Match an add/remove verb to a field in the same capability phrase.

    This distinguishes "add a comment" (a dedicated CREATE operation) from
    "add an attendee" (an UPDATE to an existing event), even when a CREATE tool
    also accepts an attendees field for newly created resources.
    """
    query_fields = query_words - action_verbs
    if not query_fields:
        return False
    texts = [str(capability.name or ""), str(capability.description or "")]
    for text in texts:
        words = [
            _canonical_token(token)
            for token in _TOKEN_RE.findall(_normalise(text))
            if len(token) > 1
        ]
        words = [
            lemma if (lemma := _MUTATION_TOKEN_LEMMAS.get(word)) else word
            for word in words
        ]
        action_positions = [index for index, token in enumerate(words) if token in action_verbs]
        field_positions = [index for index, token in enumerate(words) if token in query_fields]
        if any(abs(action_index - field_index) <= 4 for action_index in action_positions for field_index in field_positions):
            return True
    return False


def _capability_matches_requested_mutation(
    capability: Capability, query_tokens: set[str], requested_kinds: set[str],
) -> bool:
    """Require candidate-specific action and resource evidence for a write tool."""
    operation = str(capability.operation_kind or "").lower()
    if operation not in requested_kinds:
        return False
    plugin = str(capability.plugin or "")
    scoped_verbs = {
        token.rsplit(":", 1)[-1]
        for token in query_tokens
        if token.startswith(f"domainverb:{plugin}:")
    }
    words = {
        token for token in query_tokens
        if not token.startswith(("param:", "domainop:", "domainverb:", "domainread:"))
        and token not in {"intent:update", "intent:read", "typedref:key"}
    }
    verbs = scoped_verbs or ({token for token in words if token in _MUTATION_QUERY_ALIASES} - _AMBIGUOUS_MUTATION_NOUNS)
    if not verbs:
        return False

    description = re.sub(
        r"\b(?:never|not|does\s+not|doesn't|do\s+not|don't|without)\b[^.!?;]*",
        " ", str(capability.description or ""), flags=re.IGNORECASE,
    )
    action_tokens = _expanded_action_tokens(
        " ".join((capability.name, description)), operation, capability.parameters,
    )
    context_tokens = set().union(*(
        _tokens(part) for part in (
            capability.name, capability.operation_resource,
            " ".join(str(name) for name in (capability.parameters or {})),
            # Descriptions often contain the user-facing resource noun where
            # the parameter uses an internal name (e.g. "document" vs
            # ``file_id``). The small generic-field exclusion below prevents
            # shared fields such as ``content`` or ``text`` from identifying a
            # different plugin's resource by themselves.
            capability.description,
        )
    ))
    context_tokens.difference_update({
        "id", "ids", "name", "title", "content", "text", "body",
        "description", "query", "to", "from", "cc", "bcc",
        "user", "users", "value", "type", "limit", "page", "token",
    })
    for verb in verbs:
        if verb not in action_tokens:
            continue
        if verb in {"add", "adding", "added", "remove", "removing", "removed"} and operation == "update":
            # On UPDATE schemas, add/remove often means editing a collection field
            # (e.g. attendees) rather than creating/deleting the resource itself.
            if _action_field_phrase_match(capability, {verb, _MUTATION_TOKEN_LEMMAS.get(verb, verb)}, words):
                return True
            continue
        if (words - {verb}) & context_tokens:
            return True
        if (
            verb in {"assign", "unassign", "reassign"}
            and "typedref:key" in query_tokens
            and any(str(name).endswith("_key") for name in (capability.entity_params or {}))
        ):
            return True
    return False


def _expanded_action_tokens(
    text: str, operation_kind: str = "", parameters: dict[str, Any] | None = None,
) -> set[str]:
    """Normalize action inflections and schema-supported CRUD synonyms."""
    tokens = _tokens(text)
    tokens.update(
        lemma for token in tuple(tokens)
        if (lemma := _MUTATION_TOKEN_LEMMAS.get(token))
    )
    if tokens & {"reassignment", "reassignments", "assignee", "assignees"}:
        tokens.add("assign")
    param_words = set().union(*(
        _word_tokens(str(name)) for name in (parameters or {})
    )) if parameters else set()
    if operation_kind == "update":
        # Generic change verbs are compatible with UPDATE. Provider-specific verbs
        # such as archive/publish remain metadata-matched by their actual capability
        # name/description rather than being sprayed across every UPDATE tool.
        # Only broad change verbs are shared by arbitrary UPDATE schemas.
        # Specific verbs (move, rename, star, transition, etc.) must come from
        # the individual capability name/description, otherwise unrelated tools
        # such as update_file_content become false positives.
        tokens.update({"change", "edit", "modify", "update"})
        # Time-bearing UPDATE schemas support common scheduling language even
        # when the provider description uses the generic verb "update".
        if param_words & {"start", "end", "time", "date", "datetime", "scheduled"}:
            tokens.add("reschedule")
        if param_words & {"assignee", "owner", "assigned", "assigned_to"}:
            tokens.update({"assign", "unassign", "reassign"})
    elif operation_kind == "delete":
        # These are broad user-facing equivalents for DELETE capabilities.
        # Do not add "trash": trashing and permanent deletion are distinct
        # provider operations (notably in Gmail and Drive).
        tokens.update({"cancel", "remove", "revoke"})
    return tokens


def _requested_operation_kinds_from_tokens(
    query_tokens: set[str], capabilities: list[Capability], plugin: str | None = None,
) -> set[str]:
    """Infer CRUD kinds using the request verbs and each capability's live metadata.

    For each requested verb, an operation kind is included only when a capability
    of that kind has matching action vocabulary and matching resource/parameter
    context. This keeps verbs scoped to their target plugin/resource in compound
    requests while allowing capability descriptions to refine verbs such as
    archive, publish, and add/remove-member operations.
    """
    if plugin and f"domainread:{plugin}" in query_tokens:
        return set()
    domain_marker_prefix = f"domainop:{plugin}:" if plugin else "domainop:"
    marker_kinds = {
        token.rsplit(":", 1)[-1]
        for token in query_tokens
        if token.startswith(domain_marker_prefix)
        and token.rsplit(":", 1)[-1] in {"create", "update", "delete"}
    }
    if marker_kinds:
        return marker_kinds
    words = {
        token for token in query_tokens
        if not token.startswith(("param:", "domainop:"))
        and token not in {"intent:update", "intent:read", "typedref:key"}
    }
    scoped = [
        cap for cap in capabilities
        if (not plugin or cap.plugin == plugin)
        and str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
        and str(cap.operation_kind or "").lower() in {"create", "update", "delete"}
    ]
    requested: set[str] = set()
    alias_verbs = {token for token in words if token in _MUTATION_QUERY_ALIASES}
    strong_verbs = alias_verbs - _AMBIGUOUS_MUTATION_NOUNS
    if strong_verbs:
        alias_verbs.difference_update(_AMBIGUOUS_MUTATION_NOUNS)
    elif "intent:read" in query_tokens or words & _READ_INTENT_TOKENS:
        # Ambiguous words such as "draft", "comment" and "reply" are resource
        # nouns in requests like "show my drafts" or "read the comments". Do
        # not turn those READ requests into CREATE operations just because the
        # noun is also a valid mutation verb in another sentence.
        alias_verbs.difference_update(_AMBIGUOUS_MUTATION_NOUNS)

    for verb in alias_verbs:
        alias_kind = _MUTATION_QUERY_ALIASES[verb]
        metadata_kinds: set[str] = set()
        for capability in scoped:
            operation = str(capability.operation_kind or "").lower()
            # A verb's canonical CRUD meaning is authoritative. Matching words
            # in a description are not enough to change the declared operation:
            # e.g. google_drive.delete_file says it "moves a file to trash", but
            # "move the file to folder X" is still an UPDATE, not a DELETE.
            # Field-level add/remove operations are handled separately by the
            # explicit ``intent:update`` metadata path below.
            if operation != alias_kind:
                continue
            # Ignore explicitly negated actions in descriptions (e.g. "never sends
            # the draft") so an UPDATE draft tool cannot be misrouted as SEND.
            positive_description = re.sub(
                r"\b(?:never|not|does\s+not|doesn't|do\s+not|don't|without)\b[^.!?;]*",
                " ", str(capability.description or ""), flags=re.IGNORECASE,
            )
            action_text = " ".join((capability.name, positive_description))
            action_tokens = _expanded_action_tokens(action_text, operation, capability.parameters)
            # Capability identifiers and declared parameter/resource names provide
            # the contextual part of the match. Descriptions are used for action
            # morphology, not as a substitute for a concrete target-field match.
            context_parts = [
                capability.name,
                capability.operation_resource,
                *[str(name) for name in (capability.parameters or {})],
            ]
            context_tokens = set().union(*(_tokens(part) for part in context_parts))
            companion_hits = (words - {verb}) & context_tokens
            action_match = verb in action_tokens
            if verb in {"add", "adding", "added", "remove", "removing", "removed"} and operation == "update":
                phrase_match = _action_field_phrase_match(
                    capability, {verb, _MUTATION_TOKEN_LEMMAS.get(verb, verb)}, words,
                )
                if action_match and phrase_match:
                    metadata_kinds.add(operation)
            elif action_match and companion_hits:
                metadata_kinds.add(operation)

        if metadata_kinds:
            requested.update(metadata_kinds)
        else:
            canonical_verb = _MUTATION_TOKEN_LEMMAS.get(verb, verb)
            # A target is often expressed as a display title rather than a
            # schema token (e.g. "reschedule testing13 after testing14").
            # In a domain-scoped clause, a strong UPDATE verb plus a nonempty
            # target phrase and a live UPDATE capability is sufficient to
            # classify the CRUD kind. Exact resource identity/provenance is
            # still enforced later by grounding and preflight checks.
            target_words = words - {verb, canonical_verb}
            if (
                alias_kind == "update"
                and canonical_verb in _EXPLICIT_UPDATE_VERBS
                and target_words
                and any(str(cap.operation_kind or "").lower() == "update" for cap in scoped)
            ):
                requested.add("update")
            # A typed resource key paired with an UPDATE capability's declared
            # identifier is strong, generic evidence for assignment/reassignment
            # even when the tool name itself is broader (e.g. update_issue).
            if alias_kind == "update" and "typedref:key" in query_tokens:
                if any(
                    str(cap.operation_kind or "").lower() == "update"
                    and any(str(name).endswith("_key") for name in (cap.entity_params or {}))
                    for cap in scoped
                ):
                    requested.add("update")

    # Metadata-driven field changes on an existing resource override the generic
    # add/remove aliases only for the plugin whose UPDATE schema declares that
    # field. This prevents one plugin's attendee operation from exposing another
    # plugin's unrelated CREATE or DELETE capability.
    if "intent:update" in query_tokens:
        update_field_match = any(
            str(cap.operation_kind or "").lower() == "update"
            and bool(words & set().union(*(
                _word_tokens(str(name)) for name in (cap.parameters or {})
            )))
            for cap in scoped
        )
        if update_field_match:
            requested.add("update")
            explicit_create = words & {
                "create", "creating", "created", "send", "sending", "sent", "compose",
                "composing", "composed", "invite", "inviting", "invited", "schedule",
                "scheduling", "scheduled", "post", "posting", "posted",
            }
            explicit_delete = words & {
                "delete", "deleting", "deleted", "cancel", "cancelling", "canceling",
                "cancelled", "canceled",
            }
            if not explicit_create:
                requested.discard("create")
            if not explicit_delete:
                requested.discard("delete")

    # A destructive target such as "move this file to trash" overrides the
    # generic UPDATE meaning of "move". The dedicated trash/delete verb is the
    # more specific requested operation. Field-level remove/add requests are
    # excluded here because their schema-derived ``intent:update`` marker above
    # identifies an update to an existing resource.
    destructive_verbs = words & {"delete", "cancel", "trash", "revoke"}
    if destructive_verbs and "intent:update" not in query_tokens:
        requested.discard("update")

    if (
        "typedref:key" in query_tokens
        and words & {"assign", "unassign", "reassign"}
        and any(
            str(cap.operation_kind or "").lower() == "update"
            and any(str(name).endswith("_key") for name in (cap.entity_params or {}))
            for cap in scoped
        )
    ):
        requested.add("update")

    return requested


def requested_operation_kinds_for_query(
    query: str, capabilities: list[Capability], plugin: str | None = None,
) -> set[str]:
    """Public query helper shared by routing and the write-intent guard."""
    return _requested_operation_kinds_from_tokens(
        _routing_query_tokens(query, capabilities), capabilities, plugin,
    )


def _routing_text(capability: Capability) -> str:
    params: list[str] = []
    for name, definition in (capability.parameters or {}).items():
        if isinstance(definition, dict):
            params.append(str(name))
            params.append(str(definition.get("description") or ""))
    metadata = " ".join((
        str(capability.operation_kind or ""),
        str(capability.operation_resource or ""),
        " ".join(str(value) for value in (capability.consumes or ())),
        " ".join(str(value) for value in (capability.produces or ())),
        " ".join(str(value) for value in (capability.entity_params or {}).values()),
        " ".join(str(value) for value in (capability.entity_lookup_params or {}).keys()),
    ))
    return " ".join((capability.tool_id, capability.plugin, capability.name, capability.description, metadata, *params))[:1000]


def _lexical_score(query_tokens: set[str], capability: Capability) -> float:
    query_tokens = {
        token for token in query_tokens
        if not token.startswith(("domainop:", "domainverb:", "domainread:"))
        and token not in {"typedref:key", "intent:update", "intent:read"}
    }
    if not query_tokens:
        return 0.0
    id_tokens = _tokens(f"{capability.tool_id} {capability.plugin} {capability.name}")
    parameter_name_tokens = _word_tokens(" ".join(str(name) for name in (capability.parameters or {})))
    metadata_tokens = _tokens(" ".join((
        str(capability.operation_kind or ""),
        str(capability.operation_resource or ""),
        " ".join(str(value) for value in (capability.consumes or ())),
        " ".join(str(value) for value in (capability.produces or ())),
        " ".join(str(value) for value in (capability.entity_params or {}).values()),
        " ".join(str(value) for value in (capability.entity_lookup_params or {}).keys()),
    )))
    description_parts = [str(capability.description or "")]
    for schema in (capability.parameters or {}).values():
        if isinstance(schema, dict):
            description_parts.append(str(schema.get("description") or ""))
    description_tokens = _tokens(" ".join(description_parts))

    weighted = 0.0
    for token in query_tokens:
        if token.startswith("param:"):
            if token[6:] in parameter_name_tokens:
                weighted += 2.5
            continue
        if token in id_tokens:
            weighted += 3.0
        if token in parameter_name_tokens:
            weighted += 2.5
        if token in metadata_tokens:
            weighted += 2.0
        if token in description_tokens:
            weighted += 1.0
    return max(0.0, min(1.0, weighted / (len(query_tokens) * 4.0)))


def _domain_vocabularies(capabilities: list[Capability]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build plugin vocabularies from the live catalog, including descriptions and parameters."""
    plugin_vocab: dict[str, set[str]] = {}
    for capability in capabilities:
        plugin_vocab.setdefault(capability.plugin, set()).update(_tokens(_routing_text(capability)))
    term_plugins: dict[str, set[str]] = {}
    for plugin, vocabulary in plugin_vocab.items():
        for token in vocabulary:
            term_plugins.setdefault(token, set()).add(plugin)
    return plugin_vocab, term_plugins


def _detect_domains(query_tokens: set[str], capabilities: list[Capability]) -> set[str]:
    """Detect domains from live capability metadata without provider hardcoding.

    Resource words such as ``file``, ``message`` and ``event`` are often shared
    by multiple integrations. Requiring a globally-unique vocabulary term made
    ordinary mutation requests (for example, "move the file to a folder") fail
    to identify the owning plugin. An explicit CRUD verb paired with a resource
    term is stronger evidence: only a registered WRITE/DESTRUCTIVE capability
    whose declared operation and resource context match can seed that domain.
    """
    plugin_vocab, term_plugins = _domain_vocabularies(capabilities)
    explicitly_named = {
        plugin for plugin in plugin_vocab if query_tokens & _tokens(plugin)
    }
    # If the user named an integration, do not let generic words such as
    # "message", "event" or "file" fan the request out to other plugins that
    # happen to expose similarly named resources.
    if explicitly_named:
        return explicitly_named
    domains: set[str] = set()
    for plugin, vocabulary in plugin_vocab.items():
        distinctive_terms = {
            token for token in (query_tokens & vocabulary)
            if len(term_plugins.get(token, set())) == 1
        }
        if distinctive_terms:
            domains.add(plugin)
            continue

        # Metadata-backed mutation evidence is a safe domain discriminator for
        # common resource words. It does not grant access: ``capabilities`` is
        # already permission-filtered by the caller, and execution/confirmation
        # remain enforced by the registry and pending-action store.
        domain_capabilities = [cap for cap in capabilities if cap.plugin == plugin]
        requested_kinds = _requested_operation_kinds_from_tokens(
            query_tokens, domain_capabilities, plugin,
        )
        if not requested_kinds:
            continue
        if any(
            str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
            and _capability_matches_requested_mutation(cap, query_tokens, requested_kinds)
            for cap in domain_capabilities
        ):
            domains.add(plugin)
    return domains


def _has_strong_domain_evidence(
    query_tokens: set[str], plugin: str, capabilities: list[Capability],
) -> bool:
    """Require explicit domain evidence, with a metadata-backed mutation exception."""
    plugin_tokens = _tokens(plugin)
    if any(token.startswith(f"domainop:{plugin}:") for token in query_tokens):
        return True
    if query_tokens & plugin_tokens:
        return True
    plugin_vocabularies, term_plugins = _domain_vocabularies(capabilities)
    vocabulary = plugin_vocabularies.get(plugin, set())
    distinctive_terms = {
        token for token in (query_tokens & vocabulary)
        if len(term_plugins.get(token, set())) == 1
    }
    if len(distinctive_terms) >= 2:
        return True

    # A single distinctive field/resource term is sufficient only when paired
    # with explicit mutation intent and a live WRITE capability declaring the
    # matching operation kind. This makes terse requests route without opening
    # every tool in a domain or invoking semantic retrieval unnecessarily.
    domain_caps = [cap for cap in capabilities if cap.plugin == plugin]
    if "typedref:key" in query_tokens and any(
        str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
        and str(cap.operation_kind or "").lower() == "update"
        and any(str(name).endswith("_key") for name in (cap.entity_params or {}))
        for cap in domain_caps
    ):
        return True
    requested_kinds = _requested_operation_kinds_from_tokens(query_tokens, domain_caps, plugin)
    if requested_kinds and any(
        str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
        and _capability_matches_requested_mutation(cap, query_tokens, requested_kinds)
        for cap in domain_caps
    ):
        return True
    if not requested_kinds or not distinctive_terms:
        return False
    operation_tokens = set(_MUTATION_QUERY_ALIASES)
    specific_terms = distinctive_terms - operation_tokens
    if not specific_terms:
        return False
    for capability in domain_caps:
        if (
            str(capability.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
            and str(capability.operation_kind or "").lower() in requested_kinds
            and _lexical_score(specific_terms, capability) > 0.0
        ):
            return True
    return False


def _tool_id_specificity(query_tokens: set[str], capability: Capability) -> float:
    """Measure whether query terms identify this operation, not just its plugin."""
    operation_tokens = _tokens(capability.name) - _tokens(capability.plugin)
    if not operation_tokens:
        operation_tokens = _tokens(capability.operation_resource)
    if not operation_tokens:
        return 0.0
    return len(query_tokens & operation_tokens) / len(operation_tokens)


def _ensure_mutation_seed_coverage(
    seed_ids: set[str],
    ranked: list[tuple[Capability, float, float]],
    domains: set[str],
    eligible_tool_ids: set[str],
    query_tokens: set[str],
) -> set[str]:
    """Keep query-relevant WRITE/DESTRUCTIVE candidates in each requested domain.

    Explicit CRUD metadata participates in lexical ranking. The router preserves the
    strongest matching mutation and any close alternatives (useful for compound write
    requests), while dropping weakly related mutation tools that only match a broad
    resource term. Execution and approval remain in the existing runtime.
    """
    selected = set(seed_ids)
    if not query_tokens & _MUTATION_INTENT_TOKENS and "intent:update" not in query_tokens:
        return selected

    for domain in sorted(domains):
        domain_capabilities = [row[0] for row in ranked if row[0].plugin == domain]
        requested_kinds = _requested_operation_kinds_from_tokens(
            query_tokens, domain_capabilities, domain,
        )
        selected_mutations = {
            row[0].tool_id for row in ranked
            if row[0].tool_id in selected
            and row[0].plugin == domain
            and str(row[0].category or "").upper() in {"WRITE", "DESTRUCTIVE"}
        }
        if not requested_kinds:
            # A different domain's CRUD verb must not pull unrelated writes into
            # this domain (e.g. a Jira UPDATE must not expose Drive CREATE tools).
            for tool_id in selected_mutations:
                selected.discard(tool_id)
            continue
        candidates = [
            row for row in ranked
            if row[0].tool_id in eligible_tool_ids
            and row[0].plugin == domain
            and str(row[0].category or "").upper() in {"WRITE", "DESTRUCTIVE"}
            and row[2] > 0.0
            and _capability_matches_requested_mutation(row[0], query_tokens, requested_kinds)
        ]
        if not candidates:
            continue
        candidates.sort(
            key=lambda row: (
                row[2],
                _tool_id_specificity(query_tokens, row[0]),
                row[1],
                row[0].tool_id,
            ),
            reverse=True,
        )
        best_score = candidates[0][2]
        # Keep close alternatives when the request genuinely mentions more than one
        # CRUD kind. Otherwise a broad domain/resource overlap must not retain an
        # unrelated CREATE or DELETE beside the exact UPDATE/SEND capability.
        minimum_score = best_score * 0.72
        relevant = [row for row in candidates if row[2] >= minimum_score]
        matching_kinds = [
            row for row in relevant
            if str(row[0].operation_kind or "").lower() in requested_kinds
        ]
        # Never retain an unrelated CREATE/DELETE fallback merely because the
        # requested UPDATE capability scored lower. If no metadata match exists,
        # leave this domain's writes out and let the router's expansion/fail-safe
        # behavior handle it rather than exposing the wrong mutation.
        relevant = matching_kinds
        best_ids = {row[0].tool_id for row in relevant[:max(1, min(3, len(requested_kinds)))]}
        # Remove weak mutation distractors from this domain, but preserve any
        # READ dependencies and every permission-filtered boundary.
        for tool_id in selected_mutations - best_ids:
            selected.discard(tool_id)
        for tool_id in best_ids:
            if tool_id not in selected:
                selected.add(tool_id)
                capability = next(row[0] for row in ranked if row[0].tool_id == tool_id)
                logger.info(
                    "tool_router_mutation_candidate_preserved plugin=%s tool_id=%s operation_kind=%s",
                    domain, tool_id, str(capability.operation_kind or "unknown"),
                )
    return selected


def _domain_fallback_seed_ids(
    ranked: list[tuple[Capability, float, float]],
    domains: set[str],
    sticky_tool_ids: set[str],
    *,
    query_tokens: set[str],
    max_candidates: int,
    mutation_requested: bool,
    eligible_tool_ids: set[str],
) -> set[str]:
    """Build a domain-scoped shortlist from query-specific evidence, not plugin names alone."""
    selected = set(sticky_tool_ids)
    domains = set(domains)
    if not domains:
        return selected

    # Plugin names identify the domain but must not score every tool in that
    # domain equally. Remove those tokens before scoring capability-specific
    # evidence such as operation names, descriptions and parameter metadata.
    plugin_tokens: set[str] = set()
    for domain in domains:
        plugin_tokens.update(_tokens(domain))
    specific_query_tokens = {
        token for token in query_tokens
        if not token.startswith(("domainop:", "domainverb:", "domainread:"))
        and token not in {"typedref:key", "intent:update", "intent:read"}
    } - plugin_tokens
    if not specific_query_tokens:
        return selected

    per_domain_limit = max(1, max_candidates // len(domains))
    domain_ranked: list[tuple[float, float, float, int, Capability]] = []
    for domain in sorted(domains):
        rows = [row for row in ranked if row[0].plugin == domain]
        domain_kinds = _requested_operation_kinds_from_tokens(
            query_tokens, [row[0] for row in rows], domain,
        ) if mutation_requested else set()
        # A mutation-only request needs only the declared entity lookup and
        # preflight READ dependencies added by _dependency_closure. Keeping all
        # lexical READ matches (for example changelog, thread, history, metadata
        # and search tools) makes the planner prompt large without helping the
        # requested mutation. Preserve ordinary READ tools for compound
        # read-then-write requests and for noun-only lookups such as "show drafts".
        mutation_only = bool(domain_kinds) and "intent:read" not in query_tokens and not bool(
            query_tokens & _READ_INTENT_TOKENS
        )
        scoped_rows: list[tuple[float, float, float, int, Capability]] = []
        for capability, combined, _full_lexical in rows:
            category = str(capability.category or "").upper()
            if not mutation_requested and category != "READ":
                continue
            if mutation_only and category == "READ":
                continue
            if mutation_requested and category in {"WRITE", "DESTRUCTIVE"}:
                if not _capability_matches_requested_mutation(capability, query_tokens, domain_kinds):
                    continue
            specific_score = _lexical_score(specific_query_tokens, capability)
            if specific_score <= 0.0:
                continue
            id_specificity = _tool_id_specificity(specific_query_tokens, capability)
            # On equal evidence, prefer an operation whose ID terms match the
            # request; READ wins any remaining tie for non-mutating requests.
            category_preference = 1 if category == "READ" else 0
            scoped_rows.append((specific_score, id_specificity, combined, category_preference, capability))
        scoped_rows.sort(
            key=lambda item: (item[0], item[1], item[2], item[3], item[4].tool_id),
            reverse=True,
        )
        if scoped_rows:
            # Avoid filling the shortlist with every capability that only shares
            # a weak generic word. Retain tools close to the best per-domain match.
            minimum_score = max(0.05, scoped_rows[0][0] * 0.5)
            relevant_rows = [item for item in scoped_rows if item[0] >= minimum_score]
            best_id_specificity = scoped_rows[0][1]
            if best_id_specificity >= 0.75:
                relevant_rows = [item for item in relevant_rows if item[1] >= best_id_specificity * 0.75]
        else:
            relevant_rows = []
        chosen = relevant_rows[:per_domain_limit]
        selected.update(item[4].tool_id for item in chosen)
        domain_ranked.extend(relevant_rows)

    # Explicit, metadata-supported mutations may have weak lexical scores when
    # the user supplies a natural-language verb or a typed resource key. Preserve
    # the matching CRUD capability before deciding that no domain-specific result
    # exists; otherwise a safe lexical fallback can miss a valid WRITE operation.
    if mutation_requested:
        selected = _ensure_mutation_seed_coverage(
            selected, ranked, domains, eligible_tool_ids, query_tokens,
        )
        # The fill pass below must not re-add CRUD candidates that the
        # candidate-specific mutation guard just removed. Doing so allowed a
        # broad description match (e.g. "email" in an email-draft request) to
        # put a second, wrong DELETE tool back into the final shortlist.
        selected_mutations = {
            capability.tool_id for capability, _score, _lexical in ranked
            if capability.tool_id in selected
            and str(capability.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
        }
        domain_ranked = [
            item for item in domain_ranked
            if str(item[4].category or "").upper() not in {"WRITE", "DESTRUCTIVE"}
            or item[4].tool_id in selected_mutations
        ]

    # Do not manufacture a route from a domain mention alone. At least one
    # capability must match a non-domain query term; otherwise the caller fails open.
    if len(selected) == len(sticky_tool_ids):
        return selected

    # Fill unused slots with the strongest query-specific matches across all
    # identified domains while preserving the requested domain coverage.
    domain_ranked.sort(
        key=lambda item: (item[0], item[1], item[2], item[3], item[4].tool_id),
        reverse=True,
    )
    limit = max_candidates + len(sticky_tool_ids)
    for _specific, _id_specificity, _combined, _category_preference, capability in domain_ranked:
        if len(selected) >= limit:
            break
        selected.add(capability.tool_id)
    return selected


def _try_domain_lexical_fallback(
    ranked: list[tuple[Capability, float, float]],
    query_tokens: set[str],
    detected_domains: set[str],
    capabilities: list[Capability],
    eligible_tool_ids: set[str],
    sticky_tool_ids: set[str],
    *,
    max_candidates: int,
    semantic_available: bool,
) -> ToolRoutingResult | None:
    """Return a conservative domain shortlist only with strong catalog evidence."""
    strong_domains = {
        domain for domain in detected_domains
        if _has_strong_domain_evidence(query_tokens, domain, capabilities)
    }
    if not strong_domains:
        return None

    fallback_seeds = _domain_fallback_seed_ids(
        ranked, strong_domains, sticky_tool_ids,
        query_tokens=query_tokens,
        max_candidates=max_candidates,
        mutation_requested=bool(query_tokens & _MUTATION_INTENT_TOKENS),
        eligible_tool_ids=eligible_tool_ids,
    )
    if not (fallback_seeds - sticky_tool_ids):
        return None

    dependency_cap = max(32, min(64, max_candidates * 4 + len(strong_domains)))
    selected, blocked_mutations, overflow = _dependency_closure(
        fallback_seeds, capabilities, eligible_tool_ids, max_size=dependency_cap,
    )
    if overflow:
        logger.warning(
            "tool_router_domain_fallback_dependency_overflow domains=%s eligible=%d",
            ",".join(sorted(strong_domains)), len(eligible_tool_ids),
        )
        return None
    selected.difference_update(blocked_mutations)
    if not selected:
        return None

    top_score = ranked[0][1] if ranked else 0.0
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = max(0.0, min(1.0, top_score - second_score))
    logger.info(
        "tool_router_domain_lexical_fallback domains=%s confidence=%.3f "
        "selected=%d eligible=%d semantic_available=%s mutation_requested=%s",
        ",".join(sorted(strong_domains)), top_score, len(selected), len(eligible_tool_ids),
        semantic_available, bool(query_tokens & _MUTATION_INTENT_TOKENS),
    )
    return ToolRoutingResult(
        selected, top_score, margin, "lexical",
        "strong catalog-derived domain evidence; bounded query-specific lexical shortlist",
        semantic_available=semantic_available,
    )



def _try_explicit_domain_read_shortlist(
    ranked: list[tuple[Capability, float, float]],
    explicit_domains: set[str],
    capabilities: list[Capability],
    eligible_tool_ids: set[str],
    sticky_tool_ids: set[str],
    *,
    max_candidates: int,
) -> ToolRoutingResult | None:
    """Route a plugin-only follow-up to a small READ-only set.

    A message such as "in Drive" explicitly identifies a connector but has no
    operation verb to distinguish list/search/read. In that narrow case, prefer
    live-catalog READ capabilities that return collections or resources. The
    normal one-shot router expansion remains available if the bounded set is
    insufficient. No mutation capability is admitted by this fallback.
    """
    domains = set(explicit_domains or ())
    if not domains:
        return None
    ranked_by_id = {row[0].tool_id: row for row in ranked}
    by_domain: dict[str, list[Capability]] = {}
    for capability in capabilities:
        if capability.plugin not in domains or capability.tool_id not in eligible_tool_ids:
            continue
        if str(capability.category or "").upper() != "READ":
            continue
        by_domain.setdefault(capability.plugin, []).append(capability)

    seeds: set[str] = set()
    per_domain_limit = max(1, min(2, int(max_candidates or 2)))
    for domain in sorted(domains):
        choices = by_domain.get(domain) or []

        def discovery_preference(capability: Capability) -> int:
            operation_words = _tokens(capability.name)
            # For an explicitly named connector with no requested verb, broad
            # enumeration is the safest default; a generic search is next. Prefer
            # unqualified capabilities over variants such as starred/shared/date.
            preference = 2 if "list" in operation_words else 1 if "search" in operation_words else 0
            qualifiers = operation_words - {"list", "search", "find", "get", "read"}
            return preference * 10 - len(qualifiers)

        choices.sort(
            key=lambda capability: (
                ranked_by_id.get(capability.tool_id, (capability, 0.0, 0.0))[1],
                ranked_by_id.get(capability.tool_id, (capability, 0.0, 0.0))[2],
                discovery_preference(capability),
                bool((capability.result_schema or {}).get("x-row-collections")),
                bool(capability.produces),
                capability.tool_id,
            ),
            reverse=True,
        )
        seeds.update(capability.tool_id for capability in choices[:per_domain_limit])
    seeds.update(
        tool_id for tool_id in sticky_tool_ids
        if tool_id in eligible_tool_ids
        and any(
            cap.tool_id == tool_id and cap.plugin in domains
            and str(cap.category or "").upper() == "READ"
            for cap in capabilities
        )
    )
    if not seeds:
        return None

    dependency_cap = max(8, min(24, len(seeds) * 4))
    selected, _blocked, overflow = _dependency_closure(
        seeds, capabilities, eligible_tool_ids, max_size=dependency_cap,
    )
    if overflow:
        return None
    read_ids = {
        capability.tool_id for capability in capabilities
        if str(capability.category or "").upper() == "READ"
    }
    selected.intersection_update(read_ids)
    selected.intersection_update(eligible_tool_ids)
    if not selected:
        return None
    best_score = max(
        (ranked_by_id.get(tool_id, (None, 0.0, 0.0))[1] for tool_id in selected),
        default=0.0,
    )
    logger.info(
        "tool_router_explicit_domain_read_shortlist domains=%s selected=%d eligible=%d",
        ",".join(sorted(domains)), len(selected), len(eligible_tool_ids),
    )
    return ToolRoutingResult(
        selected, best_score, 0.0, "lexical",
        "explicit plugin domain; conservative READ-only shortlist",
        semantic_available=False,
    )


def _try_typed_key_read_shortlist(
    query_tokens: set[str],
    capabilities: list[Capability],
    eligible_tool_ids: set[str],
    sticky_tool_ids: set[str],
    named_domains: set[str] | None = None,
) -> ToolRoutingResult | None:
    """Route "details/status of PROJ-123" straight to READ-by-key capabilities.

    A typed resource key (e.g. SCRUM-45) is exact evidence that the user means one
    existing resource. Entity types that the catalog addresses through ``*_key``
    parameters identify which READ operations take such a key. This runs before
    the generic domain shortlists, which otherwise prefer list/search tools and
    hide the get-by-key capability. Mutating requests are not handled here.
    """
    if "typedref:key" not in query_tokens or query_tokens & _MUTATION_INTENT_TOKENS:
        return None
    key_types: set[str] = set()
    for cap in capabilities:
        if str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}:
            key_types.update(
                str(entity) for name, entity in (cap.entity_params or {}).items()
                if str(name).endswith("_key") and str(entity)
            )
    if not key_types:
        return None
    seeds: set[str] = set()
    plugins: set[str] = set()
    for cap in capabilities:
        if cap.tool_id not in eligible_tool_ids or str(cap.category or "").upper() != "READ":
            continue
        required_types = {
            str(entity) for name, entity in (cap.entity_params or {}).items()
            if name in (cap.required or ()) and str(entity)
        }
        if required_types & key_types:
            seeds.add(cap.tool_id)
            plugins.add(cap.plugin)
    if not seeds:
        return None
    # The user also named another connector (e.g. "email the details of SCRUM-45 to ..."):
    # this is a cross-plugin request, so leave it to the general router.
    if named_domains and (set(named_domains) - plugins):
        return None
    # A text/search capability in the same plugin is a cheap safety net when the key is not found.
    for cap in capabilities:
        if (
            cap.plugin in plugins and cap.tool_id in eligible_tool_ids
            and str(cap.category or "").upper() == "READ"
            and set(str(v) for v in (cap.produces or ())) & key_types
            and "search" in _tokens(cap.name)
        ):
            seeds.add(cap.tool_id)
    seeds |= {tool_id for tool_id in sticky_tool_ids if tool_id in eligible_tool_ids}
    selected, blocked, overflow = _dependency_closure(
        seeds, capabilities, eligible_tool_ids, max_size=max(16, len(seeds) * 3),
    )
    if overflow:
        return None
    selected.difference_update(blocked)
    if not selected:
        return None
    logger.info("tool_router_typed_key_read plugins=%s selected=%d", ",".join(sorted(plugins)), len(selected))
    return ToolRoutingResult(
        selected, 1.0, 1.0, "lexical", "typed resource key: READ-by-key capabilities",
    )


def _try_semantic_candidate_shortlist(
    ranked: list[tuple[Capability, float, float]],
    semantic_scores: dict[str, float] | None,
    query_tokens: set[str],
    eligible_tool_ids: set[str],
    sticky_tool_ids: set[str],
    capabilities: list[Capability],
    *,
    max_candidates: int,
) -> ToolRoutingResult | None:
    """Build a high-recall shortlist from near-tied semantic candidates.

    This path is used when semantic retrieval has returned usable vectors but the
    combined top score/margin falls below the normal confidence gate. Rather than
    exposing every authorized plugin schema (which defeats routing), retain the
    strongest semantically supported plugin domains. A small candidate set from
    each near-top domain is kept, and the normal metadata dependency closure adds
    required READ lookups/preflights. The one-shot expansion control remains the
    planner's escape hatch if the shortlist is insufficient.

    The path requires both a semantic vector and lexical evidence for each seed;
    it never routes a capability based on an embedding-only match. Non-mutating
    requests only receive READ capabilities. Mutation requests still rely on the
    existing dependency closure, confirmation-required IDs and executor checks.
    """
    if not semantic_scores or not ranked:
        return None

    top_score = float(ranked[0][1])
    if top_score < 0.42:
        return None

    mutation_requested = bool(query_tokens & _MUTATION_INTENT_TOKENS)
    # Keep semantic candidates close to the best score. The 0.20 band deliberately
    # retains two genuinely plausible domains in low-margin cases such as 0.524 vs
    # 0.468, instead of trusting a noisy domain detector or failing open to 80 tools.
    score_floor = max(0.30, top_score - 0.20)
    by_domain: dict[str, list[tuple[Capability, float, float]]] = {}
    for capability, score, lexical in ranked:
        if capability.tool_id not in semantic_scores:
            continue
        if capability.tool_id not in eligible_tool_ids or lexical <= 0.0 or score < score_floor:
            continue
        category = str(capability.category or "").upper()
        if not mutation_requested and category != "READ":
            continue
        by_domain.setdefault(str(capability.plugin or ""), []).append((capability, score, lexical))

    by_domain.pop("", None)
    if not by_domain:
        return None

    domain_order = sorted(
        by_domain,
        key=lambda domain: (by_domain[domain][0][1], by_domain[domain][0][2], domain),
        reverse=True,
    )[:3]
    seeds: set[str] = set()
    per_domain_limit = max(1, min(3, max_candidates // max(1, len(domain_order))))
    for domain in domain_order:
        rows = sorted(
            by_domain[domain],
            key=lambda row: (row[1], row[2], row[0].tool_id),
            reverse=True,
        )
        best_score = rows[0][1]
        for capability, score, lexical in rows:
            if len(seeds) >= max_candidates:
                break
            # One best tool per domain is mandatory. Add a second/third only when
            # its evidence remains close to that domain's best candidate.
            if score < max(0.28, best_score * 0.62) or lexical < 0.015:
                continue
            seeds.add(capability.tool_id)
            if sum(1 for row in seeds if row.split('.', 1)[0] == domain) >= per_domain_limit:
                break
        if len(seeds) >= max_candidates:
            break

    if not seeds:
        return None

    seed_ids = seeds | (set(sticky_tool_ids) & set(eligible_tool_ids))
    if mutation_requested:
        seed_ids = _ensure_mutation_seed_coverage(
            seed_ids, ranked, set(domain_order), eligible_tool_ids, query_tokens,
        )
    dependency_cap = max(24, min(48, max_candidates * 4 + len(domain_order)))
    selected, blocked_mutations, overflow = _dependency_closure(
        seed_ids, capabilities, eligible_tool_ids, max_size=dependency_cap,
    )
    if overflow:
        logger.warning(
            "tool_router_semantic_shortlist_dependency_overflow domains=%s eligible=%d",
            ",".join(domain_order), len(eligible_tool_ids),
        )
        return None
    selected.difference_update(blocked_mutations)
    if not selected:
        return None

    second_score = float(ranked[1][1]) if len(ranked) > 1 else 0.0
    margin = max(0.0, min(1.0, top_score - second_score))
    logger.info(
        "tool_router_semantic_shortlist domains=%s seeds=%d selected=%d eligible=%d "
        "confidence=%.3f margin=%.3f semantic_candidates=%d mutation_requested=%s",
        ",".join(domain_order), len(seeds), len(selected), len(eligible_tool_ids),
        top_score, margin, len(semantic_scores), mutation_requested,
    )
    return ToolRoutingResult(
        selected, top_score, margin, "hybrid",
        "bounded high-recall shortlist from near-top semantic plugin candidates",
        semantic_available=True,
    )


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return max(0.0, min(1.0, (dot / (left_norm * right_norm) + 1.0) / 2.0))


def _cache_key(capability: Capability, routing_text: str) -> str:
    material = json.dumps({
        "id": capability.tool_id,
        "text": routing_text,
        "parameters": capability.parameters,
        "operation_resource": capability.operation_resource,
        "consumes": capability.consumes,
        "produces": capability.produces,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _cache_put(key: str, vector: list[float]) -> None:
    _DESCRIPTION_VECTOR_CACHE[key] = vector
    _DESCRIPTION_VECTOR_CACHE.move_to_end(key)
    while len(_DESCRIPTION_VECTOR_CACHE) > _DESCRIPTION_VECTOR_CACHE_MAX:
        _DESCRIPTION_VECTOR_CACHE.popitem(last=False)


async def _semantic_scores(
    query: str,
    capabilities: list[Capability],
    *,
    user_id: str,
    tenant_id: str,
) -> dict[str, float] | None:
    """Embed a bounded lexical candidate pool; any RPC issue degrades to lexical."""
    if not query or not capabilities:
        return None
    stage = "prepare"
    cache_hits = 0
    cache_misses = 0
    started = time.monotonic()
    try:
        from sharedlib.embedding_client import embed_texts

        # Two authenticated RPCs (one query batch and one <=8 passage batch),
        # each individually capped at three seconds by embedding_client.py.
        # The RAG handler serializes CPU-bound ONNX inference; large cold-cache
        # passage batches can outlive the RPC deadline and keep the inference lock
        # occupied after the caller times out.
        deadline_seconds = 6.0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + deadline_seconds

        missing: list[tuple[Capability, str, str]] = []
        vectors_by_id: dict[str, list[float]] = {}
        bounded_capabilities = capabilities[:_SEMANTIC_CANDIDATE_POOL_MAX]
        for capability in bounded_capabilities:
            routing_text = _routing_text(capability)
            key = _cache_key(capability, routing_text)
            cached = _DESCRIPTION_VECTOR_CACHE.get(key)
            if cached is not None:
                cache_hits += 1
                _DESCRIPTION_VECTOR_CACHE.move_to_end(key)
                vectors_by_id[capability.tool_id] = cached
            else:
                cache_misses += 1
                missing.append((capability, routing_text, key))

        remaining = deadline - loop.time()
        if remaining <= 0:
            logger.info(
                "tool_router_embeddings_unavailable stage=before_query reason=deadline_exceeded "
                "cache_hits=%d cache_misses=%d duration_ms=%d",
                cache_hits, cache_misses, int((time.monotonic() - started) * 1000),
            )
            return None
        stage = "query"
        query_vectors = await asyncio.wait_for(
            embed_texts([query[:1000]], purpose="query", user_id=user_id, tenant_id=tenant_id),
            timeout=remaining,
        )
        if not query_vectors or len(query_vectors) != 1:
            logger.info(
                "tool_router_embeddings_unavailable stage=query reason=invalid_query_batch "
                "returned_count=%d cache_hits=%d cache_misses=%d",
                len(query_vectors or []), cache_hits, cache_misses,
            )
            return None
        query_vector = query_vectors[0]

        # The client permits up to 32 texts, but the router intentionally uses
        # a smaller cold-cache batch to fit the RAG worker's CPU/time budget.
        if missing:
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.info(
                    "tool_router_embeddings_unavailable stage=before_passage reason=deadline_exceeded "
                    "cache_hits=%d cache_misses=%d duration_ms=%d",
                    cache_hits, cache_misses, int((time.monotonic() - started) * 1000),
                )
                return None
            stage = "passage"
            passage_vectors = await asyncio.wait_for(
                embed_texts(
                    [entry[1] for entry in missing], purpose="passage",
                    user_id=user_id, tenant_id=tenant_id,
                ),
                timeout=remaining,
            )
            if len(passage_vectors) != len(missing):
                logger.info(
                    "tool_router_embeddings_unavailable stage=passage reason=batch_count_mismatch "
                    "expected_count=%d returned_count=%d cache_hits=%d cache_misses=%d",
                    len(missing), len(passage_vectors), cache_hits, cache_misses,
                )
                return None
            for (capability, _text, key), vector in zip(missing, passage_vectors):
                _cache_put(key, vector)
                vectors_by_id[capability.tool_id] = vector

        scores = {
            tool_id: _cosine(query_vector, vector)
            for tool_id, vector in vectors_by_id.items()
        }
        logger.info(
            "tool_router_embeddings_complete candidate_count=%d batch_limit=%d "
            "cache_hits=%d cache_misses=%d duration_ms=%d",
            len(bounded_capabilities), _SEMANTIC_CANDIDATE_POOL_MAX, cache_hits, cache_misses,
            int((time.monotonic() - started) * 1000),
        )
        return scores
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # EmbeddingClientError messages are fixed, non-payload diagnostics defined by
        # sharedlib.embedding_client. Do not log arbitrary exception text from RPCs.
        safe_detail = ""
        if type(exc).__name__ in {"EmbeddingClientError", "EmbeddingClientBusy"}:
            safe_detail = str(exc).replace("\n", " ")[:140]
        logger.info(
            "tool_router_embeddings_unavailable stage=%s error_type=%s detail=%s "
            "cache_hits=%d cache_misses=%d duration_ms=%d",
            stage, type(exc).__name__, safe_detail, cache_hits, cache_misses,
            int((time.monotonic() - started) * 1000),
        )
        return None


def dependency_safe_eligible_tool_ids(
    catalog: CapabilityCatalog, eligible_tool_ids: set[str],
) -> set[str]:
    """Remove authorized mutations whose explicitly required preflight READ is ineligible.

    This is a routing-safety subset only. It does not grant or revoke permissions;
    executor-side authorization remains authoritative.
    """
    eligible = {str(value) for value in eligible_tool_ids}
    blocked: set[str] = set()
    for capability in catalog.all():
        if capability.tool_id not in eligible or str(capability.category).upper() not in {"WRITE", "DESTRUCTIVE"}:
            continue
        preflight = capability.preflight_read if isinstance(capability.preflight_read, dict) else {}
        read_name = str(preflight.get("tool") or "").strip()
        if not read_name:
            continue
        read_id = f"{capability.plugin}.{read_name}"
        read_capability = catalog.get(read_id)
        if read_id not in eligible or read_capability is None or str(read_capability.category).upper() != "READ":
            blocked.add(capability.tool_id)
    if blocked:
        logger.warning("tool_router_preflight_ineligible_mutations count=%d", len(blocked))
    return eligible - blocked


def _dependency_closure(
    seeds: set[str], catalog_capabilities: list[Capability], eligible_tool_ids: set[str],
    *, max_size: int,
) -> tuple[set[str], set[str], bool]:
    """Return (selected, blocked_mutations, overflow) using only declared metadata."""
    by_id = {cap.tool_id: cap for cap in catalog_capabilities}
    selected = {tool_id for tool_id in seeds if tool_id in eligible_tool_ids}
    blocked_mutations: set[str] = set()
    dependencies: set[str] = set()

    for tool_id in list(selected):
        mutation = by_id.get(tool_id)
        if mutation is None:
            continue
        is_read = str(mutation.category).upper() == "READ"
        if not is_read and str(mutation.category).upper() not in {"WRITE", "DESTRUCTIVE"}:
            continue
        plugin = mutation.plugin
        preflight = mutation.preflight_read if isinstance(mutation.preflight_read, dict) else {}
        preflight_name = str(preflight.get("tool") or "").strip()
        preflight_cap: Capability | None = None
        if preflight_name:
            preflight_id = f"{plugin}.{preflight_name}"
            preflight_cap = by_id.get(preflight_id)
            if preflight_id not in eligible_tool_ids or preflight_cap is None or str(preflight_cap.category).upper() != "READ":
                blocked_mutations.add(tool_id)
                continue
            dependencies.add(preflight_id)

        resource_types = {
            str(value) for value in (mutation.entity_params or {}).values() if str(value)
        }
        resource_types.update(str(value) for value in (mutation.consumes or ()) if str(value))
        if is_read:
            # A READ that requires a resource ID is unusable without a way to
            # discover it, so it gets the same lookup companion as a mutation.
            resource_types = {
                str(value) for name, value in (mutation.entity_params or {}).items()
                if name in mutation.required and str(value)
            }
        # A declared preflight READ already resolves/validates the resource it
        # consumes. Do not additionally expose a broad search/lookup tool for
        # that same type: it increases prompt size and gives the planner
        # unnecessary alternatives. Other entity types still get their
        # dedicated lookup tools (e.g. Jira's user lookup for assignment).
        preflight_resource_types: set[str] = set()
        if preflight_cap is not None:
            preflight_resource_types.update(
                str(value) for value in (preflight_cap.entity_params or {}).values() if str(value)
            )
            preflight_resource_types.update(
                str(value) for value in (preflight_cap.consumes or ()) if str(value)
            )
        unresolved_resource_types = resource_types - preflight_resource_types
        # Keep the dependency closure compact. Select one READ resolver per
        # unresolved resource type instead of exposing every tool that happens
        # to produce/lookup that type. Dedicated entity lookups take priority;
        # otherwise choose the lightest producer (fewest required parameters).
        # The planner can request one bounded expansion if the selected lookup
        # is insufficient, while the execution layer still enforces provenance.
        lookup_candidates_by_type: dict[str, list[Capability]] = {}
        producer_candidates_by_type: dict[str, list[Capability]] = {}
        for candidate in catalog_capabilities:
            if candidate.plugin != plugin or str(candidate.category).upper() != "READ":
                continue
            if candidate.tool_id not in eligible_tool_ids:
                continue
            for entity_type in (candidate.entity_lookup_params or {}):
                entity_type = str(entity_type)
                if entity_type in unresolved_resource_types:
                    lookup_candidates_by_type.setdefault(entity_type, []).append(candidate)
            for entity_type in (candidate.produces or ()):
                entity_type = str(entity_type)
                if entity_type in unresolved_resource_types:
                    producer_candidates_by_type.setdefault(entity_type, []).append(candidate)

        for entity_type in sorted(unresolved_resource_types):
            lookup_candidates = lookup_candidates_by_type.get(entity_type, [])
            if lookup_candidates:
                chosen = min(
                    lookup_candidates,
                    key=lambda candidate: (
                        len(candidate.required),
                        len(candidate.parameters),
                        candidate.name,
                    ),
                )
                dependencies.add(chosen.tool_id)
                continue

            producers = producer_candidates_by_type.get(entity_type, [])
            if producers:
                chosen = min(
                    producers,
                    key=lambda candidate: (
                        len(candidate.required),
                        len(candidate.parameters),
                        len(candidate.entity_params or {}),
                        candidate.name,
                    ),
                )
                dependencies.add(chosen.tool_id)

    selected.difference_update(blocked_mutations)
    selected.update(dependencies)
    # A dependency is never silently dropped to fit the seed shortlist.
    if len(selected) > max_size:
        return set(eligible_tool_ids) - blocked_mutations, blocked_mutations, True
    return selected, blocked_mutations, False


def _ranked_candidates(
    capabilities: list[Capability], query_tokens: set[str], semantic_scores: dict[str, float] | None,
) -> list[tuple[Capability, float, float]]:
    ranked: list[tuple[Capability, float, float]] = []
    for capability in capabilities:
        lexical = _lexical_score(query_tokens, capability)
        if semantic_scores is None or capability.tool_id not in semantic_scores:
            # Semantic vectors are intentionally fetched only for a bounded
            # candidate pool. An unembedded capability must retain its lexical
            # score; assigning it a semantic score of zero unfairly suppresses
            # it and damages recall outside that pool.
            combined = lexical
        else:
            semantic = semantic_scores[capability.tool_id]
            combined = 0.40 * lexical + 0.60 * semantic
        ranked.append((capability, max(0.0, min(1.0, combined)), lexical))
    ranked.sort(key=lambda item: (item[1], item[2], item[0].tool_id), reverse=True)
    return ranked


async def _classify_candidates(
    query: str,
    recent_user_text: str,
    candidates: list[tuple[Capability, float, float]],
    *,
    user_id: str,
    tenant_id: str,
) -> tuple[set[str] | None, int | None, int | None, bool]:
    """One direct small-model call; never uses the planner or its fallback path."""
    model = str(getattr(settings, "TOOL_ROUTER_CLASSIFIER_MODEL", "") or "").strip()
    if not model:
        logger.info("tool_router_classifier_unavailable reason=model_not_configured")
        return None, None, None, False
    timeout = float(getattr(settings, "TOOL_ROUTER_CLASSIFIER_TIMEOUT_SECONDS", 4.0) or 4.0)
    timeout = max(0.5, min(8.0, timeout))
    output_tokens = 128
    candidate_rows = [
        {
            "tool_id": capability.tool_id,
            "plugin": capability.plugin,
            "name": capability.name,
            "description": str(capability.description or "")[:160],
            "operation": str(capability.operation_kind or ""),
            "resource": str(capability.operation_resource or ""),
        }
        for capability, _score, _lexical in candidates[:24]
    ]
    prompt_payload = {
        "current_request": str(query or "")[:1200],
        "recent_user_context": str(recent_user_text or "")[:900],
        "ranked_candidates": candidate_rows,
    }
    cache_material = {
        "model": model, "tenant": str(tenant_id or ""), "user": str(user_id or ""),
        "payload": prompt_payload,
    }
    cache_key = hashlib.sha256(
        json.dumps(cache_material, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    now = time.monotonic()
    cached = _CLASSIFIER_DECISION_CACHE.get(cache_key)
    if cached is not None:
        cached_at, selected_ids, prompt_tokens, completion_tokens = cached
        if now - cached_at <= _CLASSIFIER_DECISION_CACHE_TTL_SECONDS:
            _CLASSIFIER_DECISION_CACHE.move_to_end(cache_key)
            logger.info("tool_router_classifier_cache_hit age_ms=%d selected=%d", int((now - cached_at) * 1000), len(selected_ids))
            return set(selected_ids), None, None, True
        _CLASSIFIER_DECISION_CACHE.pop(cache_key, None)
    messages = [
        {
            "role": "system",
            "content": (
                "Select only the capability IDs needed for the user's current request. "
                "Use the recent context only to resolve an obvious follow-up. Return exactly one JSON object "
                "with key selected_tool_ids and an array of exact tool_id strings. Do not invent IDs."
            ),
        },
        {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False, separators=(",", ":"))},
    ]
    prompt_chars = sum(len(str(message.get("content") or "")) for message in messages)
    try:
        import litellm
        from package.app.agent.llm_factory import get_agent_completion_config

        # This selects the configured classifier model directly. It does not call
        # _model_step, PLANNER_FALLBACK_MODEL, or the main planner completion loop.
        kwargs = get_agent_completion_config(model=model, max_tokens=output_tokens)
        kwargs["timeout"] = timeout
        if "max_completion_tokens" in kwargs:
            kwargs["max_completion_tokens"] = output_tokens
        elif "max_tokens" in kwargs:
            kwargs["max_tokens"] = output_tokens
        response = await asyncio.wait_for(
            litellm.acompletion(messages=messages, **kwargs), timeout=timeout,
        )
        choices = getattr(response, "choices", None) or []
        if not choices:
            return None, None, None, False
        message = getattr(choices[0], "message", None)
        content = str(getattr(message, "content", None) or "").strip()
        usage = getattr(response, "usage", None)
        prompt_tokens = _usage_value(usage, "prompt_tokens")
        completion_tokens = _usage_value(usage, "completion_tokens")
        output_chars = len(content)
        logger.info(
            "tool_router_classifier_usage model=%s prompt_tokens=%s completion_tokens=%s "
            "input_chars=%d input_tokens_estimate=%d input_estimate_source=%s "
            "output_chars=%d output_tokens_estimate=%d output_estimate_source=%s",
            model, prompt_tokens, completion_tokens, prompt_chars, int(round(prompt_chars / 4.0)),
            "provider" if prompt_tokens is not None else "estimated_chars_div_4",
            output_chars, int(round(output_chars / 4.0)),
            "provider" if completion_tokens is not None else "estimated_chars_div_4",
        )
        parsed = _parse_classifier_output(content)
        if parsed is None:
            logger.warning("tool_router_classifier_invalid_output")
            return None, prompt_tokens, completion_tokens, False
        allowed = {row[0].tool_id for row in candidates[:24]}
        selected = {tool_id for tool_id in parsed if tool_id in allowed}
        if not selected or selected != parsed:
            logger.warning(
                "tool_router_classifier_invalid_selection selected_count=%d candidate_count=%d",
                len(selected), len(allowed),
            )
            return None, prompt_tokens, completion_tokens, False
        _CLASSIFIER_DECISION_CACHE[cache_key] = (
            time.monotonic(), tuple(sorted(selected)), prompt_tokens, completion_tokens,
        )
        _CLASSIFIER_DECISION_CACHE.move_to_end(cache_key)
        while len(_CLASSIFIER_DECISION_CACHE) > _CLASSIFIER_DECISION_CACHE_MAX:
            _CLASSIFIER_DECISION_CACHE.popitem(last=False)
        return selected, prompt_tokens, completion_tokens, False
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.info("tool_router_classifier_unavailable error_type=%s", type(exc).__name__)
        return None, None, None, False


def _usage_value(usage: Any, field: str) -> int | None:
    value = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _parse_classifier_output(content: str) -> set[str] | None:
    text = str(content or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start:end + 1])
        except (TypeError, ValueError):
            return None
    if not isinstance(payload, dict) or not isinstance(payload.get("selected_tool_ids"), list):
        return None
    values = payload["selected_tool_ids"]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        return None
    return {value.strip() for value in values}


def _plugin_meta(display_only: bool = False) -> dict[str, str]:
    """Plugin name -> display name (+ description), from the live registry (best effort)."""
    attrs = ("display_name",) if display_only else ("display_name", "description")
    try:
        from package.app.plugins.registry import plugin_registry
        return {
            str(p.name): " ".join(str(getattr(p, attr, "") or "") for attr in attrs)
            for p in plugin_registry.all_plugins
        }
    except Exception:
        return {}


def select_plugins_for_query(
    query: str, recent_text: str, capabilities: list[Capability],
    sticky_tool_ids: set[str], *, max_plugins: int = 3,
) -> tuple[set[str], str]:
    """Pick the connector(s) a request concerns using only live catalog vocabulary.

    Returns (plugins, reason). An empty set means "no confident evidence": the caller
    must fail open to every authorized tool. Scoring is IDF-like: a word that appears
    in few plugins' tool metadata is strong evidence, a shared word ("message",
    "search") is weak. Nothing here is a per-prompt rule or a provider mapping.
    """
    plugins = sorted({cap.plugin for cap in capabilities})
    if len(plugins) <= 1:
        return set(plugins), "single connector"
    meta = _plugin_meta()
    vocab, term_plugins = _domain_vocabularies(capabilities)
    for plugin in plugins:
        vocab.setdefault(plugin, set()).update(_tokens(meta.get(plugin, "")))
        for token in vocab[plugin]:
            term_plugins.setdefault(token, set()).add(plugin)

    cleaned = _EMAIL_ADDRESS_RE.sub(" ", str(query or ""))
    q_tokens = _tokens(cleaned)
    q_words = _word_tokens(cleaned)
    if q_words & {"ticket", "tickets"}:
        q_tokens.add("issue")
    if q_words & {"mail", "mails"}:
        q_tokens.add("email")
    if q_words & {"document", "documents", "doc", "docs"}:
        q_tokens.add("file")

    # Surface words that name a connector (plugin id parts + display name), kept only when
    # unique to one connector. Matched on the raw text (optional plural "s" only), so a generic
    # word such as "team" does not count as naming "Teams".
    name_words: dict[str, set[str]] = {}
    display = _plugin_meta(display_only=True)
    for plugin in plugins:
        words = {w for w in re.findall(r"[a-z0-9]+", f"{plugin.replace('_', ' ')} {display.get(plugin, '')}".lower()) if len(w) >= 4}
        words -= {"google", "microsoft", "manage", "read", "send", "search", "track", "view", "create", "full"}
        words |= {"mail"} if any(w.endswith("mail") for w in words) else set()
        name_words[plugin] = words
    for plugin, words in name_words.items():
        others = set().union(*(w for other, w in name_words.items() if other != plugin))
        name_words[plugin] = words - others
    raw_query = cleaned.lower()

    scores: dict[str, float] = {plugin: 0.0 for plugin in plugins}
    strong: set[str] = set()
    for plugin in plugins:
        vocab_score = sum(
            1.0 / max(1, len(term_plugins.get(token, ())))
            for token in q_tokens & vocab.get(plugin, set())
        )
        scores[plugin] += min(3.0, vocab_score)
        if any(re.search(rf"\b{re.escape(word)}s?\b", raw_query) for word in name_words.get(plugin, ())):
            scores[plugin] += 3.0
            strong.add(plugin)

    # A typed resource key (SCRUM-45) is exact evidence for connectors addressing resources by key.
    if _TYPED_RESOURCE_KEY_RE.search(cleaned):
        for plugin in {
            cap.plugin for cap in capabilities
            if str(cap.category or "").upper() in {"WRITE", "DESTRUCTIVE"}
            and any(str(name).endswith("_key") for name in (cap.entity_params or {}))
        }:
            scores[plugin] += 3.0
            strong.add(plugin)

    # Follow-ups: connectors of the tools the conversation just used stay available.
    sticky_plugins = {tool_id.split(".", 1)[0] for tool_id in sticky_tool_ids if "." in tool_id}
    for plugin in sticky_plugins:
        if plugin in scores:
            scores[plugin] += 2.0
            strong.add(plugin)

    ranked = sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)
    top = ranked[0][1]
    # Weak evidence (a couple of shared words) is not enough to hide a connector: fail open.
    if top < 2.0:
        return set(), "weak connector evidence"
    if not strong:
        # Vocabulary overlap alone (no connector named, no key, no follow-up) must be decisive.
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if top < 2.5 or second > top * 0.5:
            return set(), "ambiguous connector evidence"
    chosen = {plugin for plugin, score in ranked if score >= max(1.5, top * 0.25)}
    if len(chosen) > max_plugins:
        return set(), "too many candidate connectors"
    return chosen, "connector evidence: " + ",".join(f"{p}={scores[p]:.2f}" for p in sorted(chosen))


async def select_capabilities(
    query: str,
    catalog: CapabilityCatalog,
    *,
    user_id: str,
    tenant_id: str,
    eligible_tool_ids: set[str],
    sticky_tool_ids: set[str],
    recent_user_text: str = "",
    max_candidates: int = 8,
) -> ToolRoutingResult:
    """Select a bounded plugin capability set from an already-authorized set."""
    started = time.monotonic()
    eligible = {str(value) for value in eligible_tool_ids}
    sticky = {str(value) for value in sticky_tool_ids} & eligible
    all_capabilities = [cap for cap in catalog.all() if cap.tool_id in eligible]
    catalog_ids = {cap.tool_id for cap in all_capabilities}
    eligible.intersection_update(catalog_ids)
    if not eligible:
        return ToolRoutingResult(set(), 0.0, 0.0, "none", "no eligible plugin capabilities")

    max_candidates = max(1, min(32, int(max_candidates or 8)))
    query_text = str(query or "").strip()[:1200]
    context_text = str(recent_user_text or "").strip()[:900]
    retrieval_query = "\n".join(part for part in (query_text, context_text) if part).strip()[:1600]
    query_tokens = _routing_query_tokens(retrieval_query, all_capabilities)
    # Prefer domains explicitly named in the current user message. Recent context
    # is useful for resolving pronouns, but stale domains from earlier turns must
    # not keep unrelated plugin families in a new shortlist.
    current_query_tokens = _routing_query_tokens(query_text, all_capabilities)
    if not query_tokens and sticky:
        selected, blocked, overflow = _dependency_closure(
            sticky, all_capabilities, eligible, max_size=max(32, max_candidates * 4),
        )
        if overflow:
            selected = eligible - blocked
        return ToolRoutingResult(selected, 1.0, 1.0, "sticky_only", "short follow-up retained eligible session-local tools")
    if not query_tokens:
        return ToolRoutingResult(eligible, 0.0, 0.0, "fail_open", "request has no rankable terms")

    if str(getattr(settings, "TOOL_ROUTER_GRANULARITY", "plugin")) == "plugin":
        chosen, why = select_plugins_for_query(
            query_text, context_text, all_capabilities, sticky,
            max_plugins=int(getattr(settings, "TOOL_ROUTER_MAX_PLUGINS", 3) or 3),
        )
        if not chosen:
            return ToolRoutingResult(
                eligible, 0.0, 0.0, "fail_open", f"{why}; all authorized tools retained",
            )
        selected = {cap.tool_id for cap in all_capabilities if cap.plugin in chosen}
        selected |= sticky
        logger.info("tool_router_plugin_decision plugins=%s selected=%d eligible=%d", ",".join(sorted(chosen)), len(selected), len(eligible))
        return ToolRoutingResult(selected, 1.0, 1.0, "lexical", why)

    lexical_ranked = _ranked_candidates(all_capabilities, query_tokens, None)
    current_domains = _detect_domains(current_query_tokens, all_capabilities)
    detected_domains = current_domains or _detect_domains(query_tokens, all_capabilities)

    typed_key_read = _try_typed_key_read_shortlist(
        current_query_tokens, all_capabilities, eligible, sticky,
        named_domains={d for d in detected_domains if _tokens(d) & current_query_tokens},
    )
    if typed_key_read is not None:
        return typed_key_read

    # When catalog-derived evidence clearly identifies the domain and a
    # capability-specific lexical match, route immediately. This avoids paying
    # the RAG RPC timeout on straightforward requests where semantics cannot
    # improve the shortlist. Ambiguous requests still use semantic retrieval.
    lexical_fast_path = _try_domain_lexical_fallback(
        lexical_ranked, query_tokens, detected_domains, all_capabilities, eligible, sticky,
        max_candidates=max_candidates, semantic_available=False,
    )
    if lexical_fast_path is not None:
        logger.info(
            "tool_router_lexical_fast_path domains=%s selected=%d eligible=%d",
            ",".join(sorted(detected_domains)),
            len(lexical_fast_path.selected_tool_ids), len(eligible),
        )
        return lexical_fast_path

    # A terse connector follow-up (for example, "in Drive") is explicit domain
    # evidence but has no operation-specific term. Reuse that evidence to expose
    # only a couple of READ capabilities rather than paying for a classifier and,
    # on malformed output, sending the full plugin catalog to the planner.
    if current_domains and not (current_query_tokens & _MUTATION_INTENT_TOKENS):
        explicit_read = _try_explicit_domain_read_shortlist(
            lexical_ranked, current_domains, all_capabilities, eligible, sticky,
            max_candidates=max_candidates,
        )
        if explicit_read is not None:
            return explicit_read

    # Semantically re-rank a small, diversified lexical pool. RAG inference is
    # CPU-bound and serialized; eight passages are a safer cold-cache batch than
    # 32 on the 1-vCPU deployment target. Seed up to two candidates per detected
    # domain before filling by lexical rank so a multi-domain request is not
    # crowded out by one plugin. All eligible capabilities still retain their
    # lexical score in _ranked_candidates.
    semantic_pool: list[Capability] = []
    semantic_pool_ids: set[str] = set()
    domain_seed_limit = max(
        1,
        min(
            _SEMANTIC_DOMAIN_SEEDS,
            _SEMANTIC_CANDIDATE_POOL_MAX // max(1, len(detected_domains)),
        ),
    )
    for domain in sorted(detected_domains):
        domain_count = 0
        for capability, _score, _lexical in lexical_ranked:
            if capability.plugin != domain or capability.tool_id in semantic_pool_ids:
                continue
            if len(semantic_pool) >= _SEMANTIC_CANDIDATE_POOL_MAX:
                break
            semantic_pool.append(capability)
            semantic_pool_ids.add(capability.tool_id)
            domain_count += 1
            if domain_count >= domain_seed_limit:
                break
    for row in lexical_ranked:
        if len(semantic_pool) >= _SEMANTIC_CANDIDATE_POOL_MAX:
            break
        if row[0].tool_id not in semantic_pool_ids:
            semantic_pool.append(row[0])
            semantic_pool_ids.add(row[0].tool_id)
    logger.info(
        "tool_router_semantic_pool selected=%d limit=%d domains=%d domain_seed_limit=%d",
        len(semantic_pool), _SEMANTIC_CANDIDATE_POOL_MAX,
        len(detected_domains), domain_seed_limit,
    )
    semantic_scores = await _semantic_scores(
        retrieval_query, semantic_pool, user_id=user_id, tenant_id=tenant_id,
    )
    ranked = _ranked_candidates(all_capabilities, query_tokens, semantic_scores)

    # Keep the highest-ranked tool for every detected domain, then fill the seed set.
    seed_ids: set[str] = set()
    for domain in sorted(detected_domains):
        domain_best = next((row[0] for row in ranked if row[0].plugin == domain), None)
        if domain_best is not None:
            seed_ids.add(domain_best.tool_id)
    for capability, _score, _lexical in ranked:
        if len(seed_ids) >= max_candidates + len(detected_domains):
            break
        seed_ids.add(capability.tool_id)
    if is_followup_message(query_text):
        seed_ids.update(sticky)
    if query_tokens & _MUTATION_INTENT_TOKENS:
        seed_ids = _ensure_mutation_seed_coverage(
            seed_ids, ranked, detected_domains, eligible, query_tokens,
        )

    top_score = ranked[0][1] if ranked else 0.0
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = max(0.0, min(1.0, top_score - second_score))
    covered_domains = {cap.plugin for cap, _score, _lexical in ranked if cap.tool_id in seed_ids}
    domains_covered = detected_domains.issubset(covered_domains)
    high_threshold = float(getattr(settings, "TOOL_ROUTER_HIGH_THRESHOLD", 0.82) or 0.82)
    medium_threshold = float(getattr(settings, "TOOL_ROUTER_MEDIUM_THRESHOLD", 0.65) or 0.65)
    min_margin = float(getattr(settings, "TOOL_ROUTER_MIN_MARGIN", 0.10) or 0.10)
    high_threshold = max(0.0, min(1.0, high_threshold))
    medium_threshold = max(0.0, min(high_threshold, medium_threshold))
    min_margin = max(0.0, min(1.0, min_margin))

    # A genuine short follow-up can rely on sticky context even when the current
    # utterance alone has little lexical content. Keep a small number of newly
    # relevant candidates only when they have non-trivial lexical evidence.
    if sticky and is_followup_message(query_text):
        followup_seed_ids = set(sticky)
        if top_score >= 0.20:
            # Sticky IDs preserve the concrete result/action context. Add only a
            # couple of strongly relevant current candidates; using the ordinary
            # max_candidates budget here made short follow-ups retain 15+ tools.
            additional_followup_limit = 2
            additional_followup_ids: set[str] = set()
            for row in ranked:
                if row[1] < 0.18:
                    continue
                if row[0].tool_id in followup_seed_ids:
                    continue
                additional_followup_ids.add(row[0].tool_id)
                if len(additional_followup_ids) >= additional_followup_limit:
                    break
            followup_seed_ids.update(additional_followup_ids)
        if top_score < medium_threshold:
            selected, blocked, overflow = _dependency_closure(
                followup_seed_ids, all_capabilities, eligible, max_size=max(32, max_candidates * 4),
            )
            if overflow:
                selected = eligible - blocked
            selected.difference_update(blocked)
            return ToolRoutingResult(
                selected, top_score, margin, "sticky_only",
                "short follow-up retained relevant session-local tools",
            )

    # When semantic ranking returns two near-tied, query-supported candidates,
    # keep the top candidate domains instead of failing open to every connected
    # plugin. This deterministic fallback avoids an extra classifier LLM call
    # while retaining cross-domain coverage and metadata dependency closure.
    semantic_shortlist = _try_semantic_candidate_shortlist(
        ranked, semantic_scores, query_tokens, eligible, sticky, all_capabilities,
        max_candidates=max_candidates,
    ) if semantic_scores is not None and (top_score < medium_threshold or margin < min_margin) else None
    if semantic_shortlist is not None:
        return semantic_shortlist

    method: Literal["hybrid", "lexical", "classifier", "fail_open", "sticky_only", "none"]
    classifier_prompt_tokens: int | None = None
    classifier_completion_tokens: int | None = None
    classifier_cache_hit = False
    if top_score < medium_threshold:
        # A low raw score can still be safely actionable when the user's terms
        # explicitly identify the plugin domain. This is a deterministic lexical
        # fallback, not a general low-confidence override: ambiguous requests
        # continue to fail open and never receive a speculative shortlist.
        domain_fallback = _try_domain_lexical_fallback(
            ranked, query_tokens, detected_domains, all_capabilities, eligible, sticky,
            max_candidates=max_candidates, semantic_available=semantic_scores is not None,
        )
        if domain_fallback is not None:
            return domain_fallback

        top_candidates = [
            {"tool_id": capability.tool_id, "score": round(score, 3), "lexical": round(lexical, 3)}
            for capability, score, lexical in ranked[:5]
        ]
        logger.info(
            "tool_router_low_confidence_fail_open confidence=%.3f margin=%.3f "
            "medium_threshold=%.3f semantic_available=%s detected_domains=%s top_candidates=%s",
            top_score, margin, medium_threshold, semantic_scores is not None,
            ",".join(sorted(detected_domains)),
            json.dumps(top_candidates, separators=(",", ":")),
        )
        return ToolRoutingResult(
            eligible, top_score, margin, "fail_open", "low routing confidence without strong domain evidence",
            semantic_available=semantic_scores is not None,
        )

    if top_score >= high_threshold and margin >= min_margin and domains_covered:
        method = "hybrid" if semantic_scores is not None else "lexical"
        reason = "high confidence, sufficient margin, and detected domains covered"
    else:
        candidate_pool: list[tuple[Capability, float, float]] = []
        # Classify a compact candidate pool only once and only for medium confidence.
        pool_limit = min(24, max(max_candidates * 3, len(detected_domains)))
        candidate_pool = []
        candidate_pool_ids: set[str] = set()
        for domain in sorted(detected_domains):
            domain_best = next((row for row in ranked if row[0].plugin == domain), None)
            if domain_best is not None and domain_best[0].tool_id not in candidate_pool_ids:
                candidate_pool.append(domain_best)
                candidate_pool_ids.add(domain_best[0].tool_id)
        for row in ranked:
            if len(candidate_pool) >= pool_limit:
                break
            if row[0].tool_id not in candidate_pool_ids:
                candidate_pool.append(row)
                candidate_pool_ids.add(row[0].tool_id)
        classified, classifier_prompt_tokens, classifier_completion_tokens, classifier_cache_hit = await _classify_candidates(
            query_text, context_text, candidate_pool, user_id=user_id, tenant_id=tenant_id,
        )
        if classified is None:
            # A malformed/empty classifier response must not immediately expose
            # the entire plugin catalog when semantic retrieval already supplied
            # grounded candidates. Reuse that bounded pool first, preserving the
            # normal permission boundary and one-shot expansion escape hatch.
            semantic_fallback = _try_semantic_candidate_shortlist(
                ranked, semantic_scores, query_tokens, eligible, sticky, all_capabilities,
                max_candidates=max_candidates,
            ) if semantic_scores is not None else None
            if semantic_fallback is not None:
                logger.warning(
                    "tool_router_classifier_fallback_semantic_shortlist selected=%d eligible=%d",
                    len(semantic_fallback.selected_tool_ids), len(eligible),
                )
                return ToolRoutingResult(
                    semantic_fallback.selected_tool_ids,
                    semantic_fallback.confidence,
                    semantic_fallback.score_margin,
                    semantic_fallback.method,
                    "classifier unavailable; bounded semantic shortlist retained",
                    semantic_available=semantic_fallback.semantic_available,
                    classifier_prompt_tokens=classifier_prompt_tokens,
                    classifier_completion_tokens=classifier_completion_tokens,
                    classifier_cache_hit=classifier_cache_hit,
                )
            # If semantic evidence is unavailable, a strong explicit domain plus
            # query-specific lexical match may still produce a conservative route.
            # Preserve the legacy fail-open only as the final recall safeguard.
            domain_fallback = _try_domain_lexical_fallback(
                ranked, query_tokens, detected_domains, all_capabilities, eligible, sticky,
                max_candidates=max_candidates, semantic_available=semantic_scores is not None,
            )
            if domain_fallback is not None:
                return ToolRoutingResult(
                    domain_fallback.selected_tool_ids,
                    domain_fallback.confidence,
                    domain_fallback.score_margin,
                    domain_fallback.method,
                    domain_fallback.reason,
                    semantic_available=domain_fallback.semantic_available,
                    classifier_prompt_tokens=classifier_prompt_tokens,
                    classifier_completion_tokens=classifier_completion_tokens,
                    classifier_cache_hit=classifier_cache_hit,
                )
            logger.info(
                "tool_router_fail_open reason=classifier_unavailable_or_invalid confidence=%.3f margin=%.3f",
                top_score, margin,
            )
            return ToolRoutingResult(
                eligible, top_score, margin, "fail_open", "classifier unavailable or returned an invalid selection",
                semantic_available=semantic_scores is not None,
                classifier_prompt_tokens=classifier_prompt_tokens,
                classifier_completion_tokens=classifier_completion_tokens,
                classifier_cache_hit=classifier_cache_hit,
            )
        seed_ids = set(classified) | sticky
        # Preserve the strongest eligible capability for each explicitly detected
        # domain even when the classifier omits one of those domain candidates.
        for domain in sorted(detected_domains):
            domain_best = next((row[0] for row in ranked if row[0].plugin == domain), None)
            if domain_best is not None:
                seed_ids.add(domain_best.tool_id)
        method = "classifier"
        reason = "medium-confidence candidate set validated by the configured classifier"

    dependency_cap = max(32, min(64, max_candidates * 4 + len(detected_domains)))
    selected, blocked_mutations, overflow = _dependency_closure(
        seed_ids, all_capabilities, eligible, max_size=dependency_cap,
    )
    if overflow:
        logger.warning(
            "tool_router_dependency_overflow eligible_count=%d blocked_mutations=%d cap=%d",
            len(eligible), len(blocked_mutations), dependency_cap,
        )
        method = "fail_open"
        reason = "dependency closure exceeded its safety cap; all eligible tools retained"
    if blocked_mutations:
        logger.warning("tool_router_blocked_mutations count=%d", len(blocked_mutations))
    selected.intersection_update(eligible)
    selected.difference_update(blocked_mutations)
    if not selected:
        return ToolRoutingResult(
            eligible - blocked_mutations, top_score, margin, "fail_open", "no safe routed candidates remained",
            semantic_available=semantic_scores is not None,
            classifier_prompt_tokens=classifier_prompt_tokens,
            classifier_completion_tokens=classifier_completion_tokens,
            classifier_cache_hit=classifier_cache_hit,
        )

    logger.info(
        "tool_router_decision method=%s confidence=%.3f margin=%.3f eligible=%d selected=%d "
        "domains_detected=%d domains_covered=%d semantic=%s blocked_mutations=%d duration_ms=%d reason=%s",
        method, top_score, margin, len(eligible), len(selected), len(detected_domains),
        len(covered_domains), semantic_scores is not None, len(blocked_mutations),
        int((time.monotonic() - started) * 1000), reason[:180],
    )
    return ToolRoutingResult(
        selected, top_score, margin, method, reason,
        semantic_available=semantic_scores is not None,
        classifier_prompt_tokens=classifier_prompt_tokens,
        classifier_completion_tokens=classifier_completion_tokens,
    )
