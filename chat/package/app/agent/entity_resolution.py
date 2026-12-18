"""Bounded, tenant-scoped entity resolution using read-only provider tools.

Providers may register an async candidate lookup without coupling the runtime to
provider payload shape. Built-in adapters reuse existing READ tools; unresolved
or ambiguous names are surfaced to the user rather than guessed.
"""
from __future__ import annotations

import ast
import asyncio
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from typing import Any, Awaitable, Callable, Literal, TypeAlias

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EntityResolutionContext:
    tenant_id: str
    user_id: str
    provider: str
    session_id: str = ""
    user_role: str = "MEMBER"
    team_id: str = ""
    limit: int = 50


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    entity_id: str
    name: str
    entity_type: str
    provider: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Resolved:
    candidate: EntityCandidate
    score: float
    provenance: Literal["resolver"] = "resolver"
    confirmed: bool = False
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class Ambiguous:
    entity_type: str
    query: str
    candidates: tuple[tuple[EntityCandidate, float], ...]
    reason: str = "Several accessible entities are similarly likely."
    provenance: Literal["resolver"] = "resolver"
    score: float = 0.0
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class Suggested:
    """A plausible fuzzy candidate that requires explicit user confirmation."""
    entity_type: str
    query: str
    candidate: EntityCandidate
    score: float
    reason: str = "A similar accessible entity was found; confirmation is required."
    provenance: Literal["resolver"] = "resolver"
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class NotFound:
    entity_type: str
    query: str
    reason: str = "No sufficiently confident match was found."
    provenance: Literal["resolver"] = "resolver"
    score: float = 0.0
    cache_hit: bool = False


Resolution: TypeAlias = Resolved | Ambiguous | Suggested | NotFound
CandidateLookup = Callable[[str, EntityResolutionContext], Awaitable[list[EntityCandidate]]]


@dataclass(frozen=True, slots=True)
class EntityArgumentResolution:
    arguments: dict[str, Any]
    resolved_entities: dict[str, dict[str, Any]]
    error: str = ""


@dataclass(slots=True)
class _CacheItem:
    expires_at: float
    result: Resolution



def _escape_markdown(value: Any) -> str:
    """Keep provider-controlled labels inert in Markdown-rendered UI text."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|<>~])", r"\\\1", str(value or ""))

def _candidate_display_label(candidate: EntityCandidate) -> str:
    """Describe a match with user-facing identity fields, never opaque IDs."""
    attributes = candidate.attributes if isinstance(candidate.attributes, dict) else {}
    email = next((
        str(attributes.get(key)).strip()
        for key in ("emailAddress", "email_address", "email", "mail", "userPrincipalName")
        if attributes.get(key) not in (None, "")
    ), "")
    label = _escape_markdown(candidate.name)
    return f"{label} ({_escape_markdown(email)})" if email and _normalize(email) != _normalize(label) else label


def format_resolved_entities_for_review(resolved: dict[str, Any]) -> str:
    """Render scalar and list entity resolutions for the user approval summary."""
    parts: list[str] = []
    for key, value in (resolved or {}).items():
        if not isinstance(value, dict):
            continue
        rows = value.get("items") if isinstance(value.get("items"), list) else [value]
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = _escape_markdown(row.get("name") or "unknown")
            email = _escape_markdown(row.get("email") or "")
            suffix = f" ({email})" if email and email.casefold() != name.casefold() else ""
            parts.append(f"{key}: {name}{suffix}")
    return "\n   **Resolved target(s):** " + "; ".join(parts) if parts else ""


async def resolve_entity_arguments(
    arguments: dict[str, Any],
    entity_params: dict[str, str],
    context: EntityResolutionContext,
    *,
    resolver: "EntityResolverRegistry | None" = None,
    entity_context_params: dict[str, dict[str, str]] | None = None,
    allow_unresolved_provider_id_patterns: dict[str, str] | None = None,
) -> EntityArgumentResolution:
    """Resolve every declared entity-typed argument before tool dispatch.

    Parent/container parameters are resolved first, so channel resolution can use
    the newly-resolved team ID. An ambiguity or miss aborts the whole argument
    transformation and returns an explicit clarification message; callers must
    not execute the partially resolved arguments.
    """
    active_resolver = resolver or entity_resolver
    resolved_args = dict(arguments)
    resolved_entities: dict[str, dict[str, Any]] = {}
    # The plugin declaration order is the dependency order. Plugins that resolve
    # parent/child entities must declare the parent parameter first; the resolver
    # itself does not maintain a provider/resource-type priority table.
    for param, entity_type in entity_params.items():
        if param not in resolved_args or resolved_args[param] in (None, ""):
            continue
        original_value = resolved_args[param]
        values = original_value if isinstance(original_value, list) else [original_value]
        resolved_values: list[Any] = []
        metadata_values: list[dict[str, Any]] = []
        for value in values:
            team_value = (
                context.team_id
                if entity_type == "team"
                else (resolved_args.get("team_id") or context.team_id or "")
            )
            lookup_context = replace(context, team_id=str(team_value))
            result = await active_resolver.resolve(entity_type, str(value), lookup_context)
            if isinstance(result, Ambiguous):
                choices = "; ".join(
                    _candidate_display_label(candidate)
                    for candidate, _score in result.candidates
                )
                return EntityArgumentResolution(
                    dict(arguments), {},
                    f"I found multiple {entity_type.replace('_', ' ')} matches for '{value}': {choices}. "
                    "Please identify the exact one. Nothing was executed.",
                )
            if isinstance(result, Suggested):
                return EntityArgumentResolution(
                    dict(arguments), {},
                    f"I couldn't safely match '{value}' exactly. Did you mean "
                    f"'{_candidate_display_label(result.candidate)}'? "
                    "Please confirm before I continue. You do not need to supply an internal provider ID. Nothing was executed.",
                )
            if isinstance(result, NotFound):
                # Some providers accept both human-readable names and opaque IDs
                # in the same parameter. A permissive provider-ID regex can
                # accidentally match a title (e.g. a Calendar event named
                # "testing12"). When the schema requests lookup-first behavior,
                # try the registered READ lookup first. If it finds no candidate,
                # preserve a string matching the declared provider-ID pattern and
                # let the caller's provider READ/preflight verify the exact ID.
                # This never treats an ambiguous or fuzzy-suggested result as an ID.
                fallback_pattern = (allow_unresolved_provider_id_patterns or {}).get(param, "")
                if fallback_pattern:
                    try:
                        provider_id_match = bool(re.fullmatch(fallback_pattern, str(value).strip()))
                    except re.error:
                        provider_id_match = False
                    if provider_id_match:
                        resolved_values.append(str(value).strip())
                        logger.info(
                            "entity_lookup_not_found_provider_id_fallback provider=%s entity_type=%s",
                            context.provider, entity_type,
                        )
                        continue
                return EntityArgumentResolution(
                    dict(arguments), {},
                    f"I couldn't safely resolve '{value}' as a {entity_type.replace('_', ' ')} "
                    f"for {context.provider}. Please refine the person's or resource's name, email, or another searchable attribute. "
                    "You do not need to find an internal provider ID when this connector supports directory lookup. Nothing was executed.",
                )
            resolved_values.append(result.candidate.entity_id)
            for target_param, source_field in (entity_context_params or {}).get(param, {}).items():
                # The provider's typed READ result owns parent context (e.g. the
                # calendar containing an event). Never overwrite an explicit
                # non-default context supplied by the user/model.
                current = resolved_args.get(target_param)
                if current not in (None, "", "primary"):
                    continue
                context_value = result.candidate.attributes.get(source_field)
                if context_value not in (None, ""):
                    resolved_args[target_param] = str(context_value)
            candidate_email = next((
                str(result.candidate.attributes.get(key)).strip()
                for key in ("emailAddress", "email_address", "email", "mail", "userPrincipalName")
                if result.candidate.attributes.get(key) not in (None, "")
            ), "")
            metadata_values.append({
                "entity_type": entity_type,
                "name": result.candidate.name,
                "entity_id": result.candidate.entity_id,
                "email": candidate_email,
                "provider": result.candidate.provider,
                "score": result.score,
            })
        resolved_args[param] = resolved_values if isinstance(original_value, list) else resolved_values[0]
        if metadata_values:
            resolved_entities[param] = metadata_values[0] if len(metadata_values) == 1 else {"items": metadata_values}
    return EntityArgumentResolution(resolved_args, resolved_entities)


def entity_requires_lookup(
    value: Any,
    *,
    lookup_available: bool,
    provider_id_pattern: str = "",
    allow_user_supplied_identifier: bool = False,
    typed_evidence: bool = False,
) -> bool:
    """Decide whether an entity value should be resolved through a READ capability.

    This decision is entirely schema-driven. A resource is resolvable when its
    provider declares a READ lookup for the entity type. An explicitly allowed
    provider identifier can bypass lookup only when it matches that parameter's
    declared provider-ID pattern. No resource type or prompt phrase is special.
    """
    text = str(value or "").strip()
    if not text or typed_evidence or not lookup_available:
        return False
    if allow_user_supplied_identifier and provider_id_pattern:
        try:
            if re.fullmatch(provider_id_pattern, text):
                return False
        except re.error:
            # Invalid provider metadata must fail toward lookup, never trust an
            # unvalidated user-supplied string as a provider identifier.
            pass
    return True


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w.@#-]+", " ", str(value or "").casefold())).strip()


_PERSON_PROVIDERS = ("gmail", "slack", "teams", "jira")
_PERSON_EMAIL_KEYS = (
    "email", "email_address", "emailAddress", "mail", "userPrincipalName",
    "user_principal_name", "primaryEmail", "primary_email",
)
_PERSON_NAME_KEYS = (
    "display_name", "displayName", "real_name", "realName", "full_name",
)
_PERSON_ID_KEYS = ("id", "user_id", "userId", "accountId", "account_id", "email")


def _normalize_person_name(value: Any) -> str:
    """Normalize only Unicode/case/spacing; do not perform fuzzy matching."""
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def _normalize_person_email(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).strip().casefold()


def resolve_people_across_sources(
    name_or_email: str,
    provider_identities: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Match people across Gmail, Slack, Teams and Jira using exact identity only.

    `provider_identities` contains identity rows obtained through the caller's
    existing per-user READ paths. Email queries match exact normalized email;
    other queries match exact normalized display names. Results are grouped by
    provider. Multiple exact identities within a provider are returned as
    candidates with `ambiguous=true`; this function never selects a winner.
    """
    query = str(name_or_email or "").strip()
    if not query:
        return {"status": "not_found", "query": query, "matches": [], "ambiguous": False}
    email_query = "@" in query
    normalized_query = _normalize_person_email(query) if email_query else _normalize_person_name(query)
    matches: list[dict[str, Any]] = []
    for provider in _PERSON_PROVIDERS:
        rows = provider_identities.get(provider) or []
        if not isinstance(rows, list):
            continue
        seen: set[tuple[str, str]] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            profile = row.get("profile") if isinstance(row.get("profile"), dict) else {}
            emails = [
                str(source.get(key) or "").strip()
                for source in (row, profile) for key in _PERSON_EMAIL_KEYS
            ]
            names = [
                str(source.get(key) or "").strip()
                for source in (row, profile) for key in _PERSON_NAME_KEYS
            ]
            matched = any(_normalize_person_email(value) == normalized_query for value in emails if value) if email_query else any(
                _normalize_person_name(value) == normalized_query for value in names if value
            )
            if not matched:
                continue
            identity_id = next((str(row.get(key)).strip() for key in _PERSON_ID_KEYS if row.get(key) not in (None, "")), "")
            display_name = next((value for value in names if value), "")
            email = next((value for value in emails if value), "")
            if not identity_id:
                identity_id = email or display_name
            key = (provider, identity_id)
            if not identity_id or key in seen:
                continue
            seen.add(key)
            matches.append({
                "provider": provider,
                "identity_id": identity_id,
                "display_name": display_name,
                "email": email,
            })
    provider_counts: dict[str, int] = {}
    for item in matches:
        provider_counts[item["provider"]] = provider_counts.get(item["provider"], 0) + 1
    if email_query:
        # The exact email itself is the cross-provider identity key, but duplicate
        # distinct records inside one provider remain ambiguous.
        ambiguous = any(count > 1 for count in provider_counts.values())
    else:
        matched_emails = {_normalize_person_email(item["email"]) for item in matches if item["email"]}
        missing_email = any(not item["email"] for item in matches)
        # Same-name records are a single cross-provider identity only when every
        # match supplies the same exact email. Otherwise return candidates.
        ambiguous = any(count > 1 for count in provider_counts.values()) or (
            len(matches) > 1 and (len(matched_emails) != 1 or missing_email)
        )
    return {
        "status": "not_found" if not matches else ("ambiguous" if ambiguous else "matched"),
        "query": query,
        "match_type": "exact_email" if email_query else "exact_normalized_display_name",
        "matches": matches,
        "ambiguous": ambiguous,
        "candidates": matches if ambiguous else [],
    }


def _score(query: str, candidate: EntityCandidate) -> float:
    query_norm = _normalize(query)
    if not query_norm:
        return 0.0
    aliases = [candidate.name, candidate.entity_id]
    for key in ("email", "emailAddress", "email_address", "primaryEmail", "primary_email", "mail", "userPrincipalName", "user_principal_name", "displayName", "display_name", "key", "id", "title"):
        value = candidate.attributes.get(key) if isinstance(candidate.attributes, dict) else None
        if value not in (None, ""):
            aliases.append(str(value))
    best = 0.0
    for alias in dict.fromkeys(aliases):
        normalized = _normalize(alias)
        if not normalized:
            continue
        if query_norm == normalized:
            return 100.0
        ratio = SequenceMatcher(None, query_norm, normalized).ratio()
        if query_norm and (normalized.startswith(query_norm + " ") or normalized.endswith(" " + query_norm)):
            ratio = max(ratio, 0.82)
        best = max(best, ratio)
    # Require a high enough match to avoid fuzzy guesses for similarly named
    # business entities. The user is asked to clarify below the threshold.
    return round(best * 100.0, 2)


def _candidate(
    row: dict[str, Any], entity_type: str, provider: str,
    *, id_keys: tuple[str, ...] = ("id", "key", "value", "entity_id"),
    name_keys: tuple[str, ...] = ("name", "displayName", "display_name", "summary", "email", "mail", "userPrincipalName", "title"),
) -> EntityCandidate | None:
    expanded_id_keys = (
        *id_keys, "accountId", "account_id", "event_id", "message_id", "messageId",
        "message_ts", "ts", "thread_id", "threadId", "draft_id", "draftId",
        "channel_id", "team_id", "chat_id", "file_id", "permission_id", "project_key",
    )
    expanded_name_keys = (
        *name_keys, "emailAddress", "email_address", "summary", "subject", "text", "content",
    )
    entity_id = next((str(row[k]).strip() for k in expanded_id_keys if row.get(k) not in (None, "")), "")
    name = next((str(row[k]).strip() for k in expanded_name_keys if row.get(k) not in (None, "")), "")
    # A display name is never a provider identifier. If the lookup result does
    # not contain a stable ID/key, it is not a safe candidate for mutation.
    if not name and entity_id:
        name = entity_id
    if not entity_id or not name:
        return None
    return EntityCandidate(entity_id, name, entity_type, provider, dict(row))


def _structured_rows(value: Any) -> list[dict[str, Any]]:
    """Read structured provider data first; legacy serialized output is fallback only."""
    data = getattr(value, "data", None)
    status = getattr(value, "status", None)
    if status is not None and status != "ok":
        raise RuntimeError(f"Entity lookup did not succeed (status={status}).")
    if isinstance(data, dict):
        for key in ("items", "value", "data", "results", "channels", "teams", "files", "members", "matches", "users", "events"):
            if isinstance(data.get(key), list):
                return [item for item in data[key] if isinstance(item, dict)]
        return [data] if data else []
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    text = str(getattr(value, "text", value) or "").strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            for key in ("items", "value", "data", "results", "channels", "teams", "files", "members", "matches", "users", "events"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                parsed = [parsed]
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


class ProviderLookupAdapter:
    """Default provider lookups assembled only from registered READ tools."""

    def __init__(self, *, candidate_limit: int = 50) -> None:
        self.candidate_limit = max(1, min(100, int(candidate_limit)))

    async def __call__(self, entity_type: str, query: str, ctx: EntityResolutionContext) -> list[EntityCandidate]:
        limit = min(ctx.limit, self.candidate_limit)
        provider = ctx.provider

        # Capability-declared entity lookup: a connector READ capability opts in
        # by declaring entity_lookup_params={entity_type: query_parameter}. This
        # removes the runtime's former allowlist of entity types and means new
        # resources become resolvable by registering a READ capability, not by
        # editing a central prompt/router table.
        try:
            from package.app.plugins.registry import plugin_registry
            provider_plugin = next((p for p in plugin_registry.all_plugins if p.name == provider), None)
            if provider_plugin is not None:
                candidates: list[EntityCandidate] = []
                for definition in provider_plugin.get_tools():
                    if str(getattr(definition.category, "value", "")).upper() != "READ":
                        continue
                    query_param = (getattr(definition, "entity_lookup_params", {}) or {}).get(entity_type)
                    if not query_param:
                        continue
                    try:
                        raw = await self._tool(ctx, provider, definition.name, {str(query_param): query})
                        rows = self._rows(raw, entity_type, provider, limit)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.info(
                            "declared_entity_lookup_unavailable provider=%s tool=%s entity_type=%s error_type=%s",
                            provider, definition.name, entity_type, type(exc).__name__,
                        )
                        continue
                    for row in rows:
                        # Some providers suppress searchable identity fields (for
                        # example, a private email address). Keep the provider ID,
                        # but require confirmation when the returned candidate
                        # cannot be tied back to the supplied query by any visible
                        # identity attribute. This is generic for every entity type.
                        searchable_values = [row.name, row.entity_id]
                        searchable_values.extend(
                            str(value) for value in row.attributes.values()
                            if isinstance(value, (str, int, float)) and value not in (None, "")
                        )
                        query_norm = _normalize(query)
                        verified_query = any(_normalize(value) == query_norm for value in searchable_values)
                        if not verified_query:
                            row = EntityCandidate(
                                row.entity_id, row.name, row.entity_type, row.provider,
                                {**row.attributes, "_lookup_query_unverified": True},
                            )
                        candidates.append(row)
                    if candidates:
                        return candidates[:limit]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("declared_entity_lookup_failed entity_type=%s provider=%s error_type=%s", entity_type, provider, type(exc).__name__)

        expected_providers = {
            "team": {"teams"}, "channel": {"teams", "slack"},
            "project": {"jira"}, "jira_issue": {"jira"},
            "drive_file": {"google_drive"}, "drive_folder": {"google_drive"},
            "drive_resource": {"google_drive"},
            "mailbox_label": {"email"}, "user": {"teams"},
            "document": {"chat", "knowledge_base", "rag", "google_drive", "email", "jira", "slack", "teams"},
        }
        if provider not in expected_providers.get(entity_type, set()):
            return []
        if entity_type == "team":
            raw = await self._tool(ctx, "teams", "list_teams", {})
            return self._rows(raw, entity_type, "teams", limit)
        if entity_type == "channel":
            if provider == "slack":
                raw = await self._tool(ctx, "slack", "list_channels", {})
                rows = self._rows(raw, entity_type, "slack", limit)
                return rows or self._parse_slack_channels(raw, limit)
            if provider == "teams" and ctx.team_id:
                raw = await self._tool(ctx, "teams", "list_channels", {"team_id": ctx.team_id})
                return self._rows(raw, entity_type, "teams", limit)
            return []
        if entity_type == "project":
            raw = await self._tool(ctx, "jira", "list_projects", {})
            rows = self._rows(raw, entity_type, "jira", limit)
            return rows or self._parse_jira_projects(raw, limit)
        if entity_type == "jira_issue":
            # Existing integration exposes a bounded list read. It currently
            # defaults to one project; the caller receives NotFound if the issue
            # is outside that provider's accessible result set.
            raw = await self._tool(ctx, "jira", "search_issues", {})
            rows = self._rows(raw, entity_type, "jira", limit)
            return rows or self._parse_jira_issues(raw, limit)
        if entity_type in {"drive_file", "drive_resource"}:
            raw = await self._tool(ctx, "google_drive", "search_files", {"q": query, "max_results": limit})
            rows = self._rows(raw, entity_type, "google_drive", limit) or self._parse_drive_files(raw, entity_type, "google_drive", limit)
            if rows or entity_type == "drive_file":
                return rows
            folders = await self._tool(ctx, "google_drive", "list_folders", {"max_results": limit})
            return self._rows(folders, entity_type, "google_drive", limit) or self._parse_drive_files(folders, entity_type, "google_drive", limit)
        if entity_type == "drive_folder":
            raw = await self._tool(ctx, "google_drive", "list_folders", {"max_results": limit})
            return self._rows(raw, entity_type, "google_drive", limit) or self._parse_drive_files(raw, entity_type, "google_drive", limit)
        if entity_type == "mailbox_label":
            raw = await self._tool(ctx, "email", "list_labels", {})
            rows = self._rows(raw, entity_type, "email", limit)
            return rows or self._parse_labels(raw, limit)
        if entity_type == "user":
            return await self._resolve_user(query, ctx, limit)
        if entity_type == "document":
            return await self._documents(ctx, limit)
        return []

    async def _tool(self, ctx: EntityResolutionContext, plugin: str, tool: str, args: dict[str, Any]) -> Any:
        from package.app.plugins.registry import plugin_registry
        plugin_obj, tool_def = plugin_registry.find_tool_by_composite(plugin, tool)
        if not plugin_obj or not tool_def:
            return ""
        if getattr(tool_def.category, "value", "") != "READ":
            logger.warning("entity_lookup_rejected_non_read_tool", extra={"tool": f"{plugin}.{tool}"})
            return ""
        return await plugin_registry.dispatch_composite(
            ctx.user_id, plugin, tool, args, confirmed=False, tenant_id=ctx.tenant_id,
        )

    @staticmethod
    def _rows(raw: Any, entity_type: str, provider: str, limit: int) -> list[EntityCandidate]:
        result: list[EntityCandidate] = []
        for row in _structured_rows(raw):
            item = _candidate(row, entity_type, provider)
            if item:
                result.append(item)
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _parse_slack_channels(raw: Any, limit: int) -> list[EntityCandidate]:
        text = str(getattr(raw, "text", raw) or "")
        # Slack's current tool formats channel names as a comma-separated list;
        # Slack supports names at dispatch so the name is a valid stable handle.
        marker = "Slack channels:"
        if marker not in text:
            return []
        names = [part.strip().lstrip("#") for part in text.split(marker, 1)[1].split(",")]
        return [EntityCandidate(f"#{name}", f"#{name}", "channel", "slack") for name in names if name][:limit]

    @staticmethod
    def _parse_jira_projects(raw: Any, limit: int) -> list[EntityCandidate]:
        result = []
        for line in str(getattr(raw, "text", raw) or "").splitlines():
            match = re.match(r"\s*([A-Z][A-Z0-9_-]{1,30})\s+[—-]\s+(.+?)\s+\([^)]*\)\s*$", line)
            if match:
                result.append(EntityCandidate(match.group(1), match.group(2).strip(), "project", "jira"))
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _parse_jira_issues(raw: Any, limit: int) -> list[EntityCandidate]:
        result = []
        for line in str(getattr(raw, "text", raw) or "").splitlines():
            match = re.match(r"\s*([A-Z][A-Z0-9_-]{1,30}-\d+)\s+\[([^]]+)\]\s+(.+?)(?:\s+[—-]\s+(.+))?$", line)
            if match:
                result.append(EntityCandidate(match.group(1), match.group(3).strip(), "jira_issue", "jira", {"status": match.group(2), "assignee": match.group(4) or ""}))
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _parse_drive_files(raw: Any, entity_type: str, provider: str, limit: int) -> list[EntityCandidate]:
        result = []
        for line in str(getattr(raw, "text", raw) or "").splitlines():
            # Drive formatter emits a stable `id:...` token for resolver use.
            id_match = re.search(r"\bid:([^\s`]+)", line)
            if not id_match:
                continue
            name_match = re.search(r"\*\*(?:\[([^]]+)\](?:\([^)]*\))?|([^*]+))\*\*", line)
            name = (name_match.group(1) or name_match.group(2)).strip() if name_match else id_match.group(1)
            result.append(EntityCandidate(id_match.group(1), name, entity_type, provider))
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _parse_labels(raw: Any, limit: int) -> list[EntityCandidate]:
        result = []
        for line in str(getattr(raw, "text", raw) or "").splitlines():
            if ":" not in line:
                continue
            label_type, names = line.split(":", 1)
            if label_type.strip().casefold() not in {"system", "custom"}:
                continue
            for token in names.split(","):
                token = token.strip()
                if not token:
                    continue
                match = re.match(r"(.+?)\s+\[id:([^]\s]+)\]$", token)
                name, entity_id = (match.group(1).strip(), match.group(2).strip()) if match else (token, token)
                result.append(EntityCandidate(entity_id, name, "mailbox_label", "email"))
                if len(result) >= limit:
                    return result
        return result

    async def _resolve_user(self, query: str, ctx: EntityResolutionContext, limit: int) -> list[EntityCandidate]:
        result: list[EntityCandidate] = []
        team_ids: list[str] = [ctx.team_id] if ctx.team_id else []
        if not team_ids:
            teams_raw = await self._tool(ctx, "teams", "list_teams", {})
            team_ids = [item.entity_id for item in self._rows(teams_raw, "team", "teams", min(limit, 10))]
        for team_id in team_ids[:10]:
            raw = await self._tool(ctx, "teams", "list_members", {"team_id": team_id})
            result.extend(self._rows(raw, "user", "teams", limit - len(result)))
            if len(result) >= limit:
                break
        return result

    @staticmethod
    async def _documents(ctx: EntityResolutionContext, limit: int) -> list[EntityCandidate]:
        from package.app.agent.tools import fetch_knowledge_documents_result
        result = await fetch_knowledge_documents_result(ctx.user_id, ctx.user_role, ctx.tenant_id)
        if result.get("status") == "error":
            return []
        candidates = []
        for row in result.get("documents") or []:
            if not isinstance(row, dict) or not row.get("doc_id") or not row.get("source"):
                continue
            candidates.append(EntityCandidate(str(row["doc_id"]), str(row["source"]), "document", "knowledge_base", row))
            if len(candidates) >= limit:
                break
        return candidates


class EntityResolverRegistry:
    """Resolver registry with ambiguity handling and a tenant/user/provider TTL cache."""

    def __init__(
        self,
        lookup: Callable[[str, str, EntityResolutionContext], Awaitable[list[EntityCandidate]]] | None = None,
        *, ttl_seconds: float = 120.0, max_entries: int = 2048,
        min_score: float = 86.0, ambiguity_margin: float = 7.0,
        lookup_timeout_seconds: float = 8.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lookup = lookup
        self._adapter = ProviderLookupAdapter()
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.max_entries = max(10, int(max_entries))
        self.min_score = float(min_score)
        self.ambiguity_margin = float(ambiguity_margin)
        self.lookup_timeout_seconds = max(0.001, float(lookup_timeout_seconds))
        self._clock = clock
        self._cache: dict[tuple[str, str, str, str, str, str, str, int], _CacheItem] = {}
        self._registered: dict[str, CandidateLookup] = {}
        self._lock = asyncio.Lock()

    def register(self, entity_type: str, lookup: CandidateLookup) -> None:
        """Register a provider-independent resolver; entity type is explicit."""
        self._registered[entity_type] = lookup

    async def resolve(self, entity_type: str, query: str, ctx: EntityResolutionContext) -> Resolution:
        query = str(query or "").strip()
        if not query:
            return NotFound(entity_type, query, "No entity name or identifier was supplied.")
        if not ctx.user_id or not ctx.tenant_id or not ctx.provider:
            return NotFound(entity_type, query, "User, tenant, or provider context is unavailable.")
        key = (
            ctx.tenant_id, ctx.user_id, ctx.provider, entity_type,
            _normalize(query), str(ctx.team_id or ""), str(ctx.user_role or "MEMBER"),
            max(1, min(int(ctx.limit), 100)),
        )
        now = self._clock()
        async with self._lock:
            cached = self._cache.get(key)
            if cached and cached.expires_at > now:
                return _mark_cache_hit(cached.result)
            if cached:
                self._cache.pop(key, None)

        try:
            lookup = self._registered.get(entity_type)
            if lookup:
                lookup_coro = lookup(query, ctx)
            elif self._lookup:
                lookup_coro = self._lookup(entity_type, query, ctx)
            else:
                lookup_coro = self._adapter(entity_type, query, ctx)
            candidates = await asyncio.wait_for(lookup_coro, timeout=self.lookup_timeout_seconds)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return NotFound(entity_type, query, "The provider lookup timed out; no entity was selected.")
        except Exception as exc:
            logger.warning("entity_lookup_failed type=%s provider=%s error_type=%s", entity_type, ctx.provider, type(exc).__name__)
            return NotFound(entity_type, query, "The provider lookup is unavailable; no entity was selected.")

        unique: dict[tuple[str, str], EntityCandidate] = {}
        for candidate in candidates[: max(1, min(ctx.limit, 100))]:
            if candidate.entity_type == entity_type and candidate.entity_id and candidate.name:
                unique[(candidate.entity_id, candidate.name)] = candidate
        scored = sorted(((candidate, _score(query, candidate)) for candidate in unique.values()), key=lambda item: item[1], reverse=True)
        result: Resolution
        if not scored:
            result = NotFound(entity_type, query)
        elif scored[0][0].attributes.get("_lookup_query_unverified") is True:
            result = Suggested(
                entity_type, query, scored[0][0], scored[0][1],
                reason="The provider returned a candidate but did not expose an identity field matching the supplied value; confirm the displayed resource before proceeding.",
            )
        elif scored[0][1] < self.min_score:
            # A plausible typo is never auto-selected. Keep a bounded suggestion
            # window for explicit confirmation instead of converting it directly
            # into a misleading "not found" result.
            if scored[0][1] >= 60.0:
                result = Suggested(entity_type, query, scored[0][0], scored[0][1])
            else:
                result = NotFound(entity_type, query, score=scored[0][1])
        else:
            eligible = [(candidate, score) for candidate, score in scored if score >= self.min_score]
            if len(eligible) > 1 and (eligible[0][1] - eligible[1][1]) < self.ambiguity_margin:
                result = Ambiguous(entity_type, query, tuple(eligible[:5]), score=eligible[0][1])
            else:
                result = Resolved(eligible[0][0], eligible[0][1], confirmed=False, cache_hit=False)

        async with self._lock:
            if len(self._cache) >= self.max_entries:
                # Expire stale rows first, then evict the earliest expiry.
                self._cache = {k: v for k, v in self._cache.items() if v.expires_at > now}
                if len(self._cache) >= self.max_entries:
                    oldest = min(self._cache, key=lambda cache_key: self._cache[cache_key].expires_at)
                    self._cache.pop(oldest, None)
            self._cache[key] = _CacheItem(now + self.ttl_seconds, result)
        return result

    async def clear_cache(self) -> None:
        async with self._lock:
            self._cache.clear()


def _mark_cache_hit(result: Resolution) -> Resolution:
    if isinstance(result, Resolved):
        return Resolved(result.candidate, result.score, confirmed=result.confirmed, cache_hit=True)
    if isinstance(result, Ambiguous):
        return Ambiguous(
            result.entity_type, result.query, result.candidates, result.reason,
            provenance=result.provenance, score=result.score, cache_hit=True,
        )
    if isinstance(result, Suggested):
        return Suggested(
            result.entity_type, result.query, result.candidate, result.score,
            result.reason, provenance=result.provenance, cache_hit=True,
        )
    return NotFound(
        result.entity_type, result.query, result.reason,
        provenance=result.provenance, score=result.score, cache_hit=True,
    )


entity_resolver = EntityResolverRegistry()
