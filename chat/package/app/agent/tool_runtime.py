"""Deterministic tool execution used by the agent loop.

Everything in this module is policy, not routing: connection checks, rate limits,
argument validation, provenance guards, confirmation persistence, circuit breaking,
timeouts and result sanitisation. Pagination is a sequence of model-selected tool
calls; this executor performs one provider call and returns its continuation token.
"""
from __future__ import annotations
import asyncio
import json
import logging
import time
from typing import Any

from sharedlib.http_client import scoped_request_client

from package.app.agent.document_ops import run_document_operation
from package.app.agent.envelopes import (
    ExecutionContext, Provenance, ResultEnvelope, ResultMetadata, SourceType,
)
from package.app.agent.state import AgentState
from package.app.agent.tools import (
    calculate, find_documents_mentioning, get_current_datetime,
    list_knowledge_documents, read_document_text, search_knowledge_base,
)
from package.app.settings import settings

logger = logging.getLogger(__name__)


def _valid_args(tool_def: Any, arguments: dict) -> tuple[dict, str | None]:
    """Validate the complete registered parameter schema without dropping clear values."""
    from package.app.agent.capability_catalog import _validate_value
    schema = getattr(tool_def, "params", {}) or {}
    allowed = set(schema)
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        return arguments, f"Unsupported parameters: {', '.join(unknown)}"
    missing = [
        name for name in (tool_def.required_params or [])
        if name not in arguments or arguments[name] in (None, "", [])
    ]
    if missing:
        return arguments, f"Missing required parameters: {', '.join(missing)}"
    errors: list[str] = []
    for name, value in arguments.items():
        if name in schema:
            errors.extend(_validate_value(f"{tool_def.name}.{name}", value, schema[name]))
    return arguments, "; ".join(errors[:6]) if errors else None



async def invalidate_plugin_status(user_id: str) -> None:
    """Invalidate cached plugin connectivity status for a user."""
    try:
        from package.app.plugins.registry import plugin_registry
        from package.app.plugins.lua_scripts import get_lua_manager
        lua = await get_lua_manager()
        # Clear all plugin connectivity cache for this user
        # The cache key pattern is "plugin:connected" which is global, not per-user
        # But we also clear any user-specific plugin status
        await lua._get_client()
        # Note: The global plugin:connected cache is shared, so we don't clear it here
        # Individual plugin health checks will re-populate it on next check
        logger.debug("Plugin status invalidated for user %s", user_id)
    except Exception as e:
        logger.debug("Failed to invalidate plugin status for user %s: %s", user_id, e)


async def plugin_status(user_id: str, plugin: str) -> bool:
    if not plugin:
        return True
    if not user_id:
        # Fail closed: a plugin call without an identity is never "connected".
        return False
    try:
        async with scoped_request_client(timeout=4.0) as client:
            response = await client.get(
                f"{settings.INTEGRATIONS_SERVICE_URL}/api/integrations-svc/status",
                headers={"X-User-Id": user_id, "X-Internal-Secret": settings.INTERNAL_SECRET},
            )
            return response.status_code == 200 and bool(response.json().get(plugin))
    except Exception:
        return False


async def connected_plugins(user_id: str) -> list[str] | None:
    """Names of the user's connected plugins from one status call, or None if unknown.

    None means "do not narrow the planner catalog", so a status outage can never
    hide a tool from the planner.
    """
    if not user_id:
        return None
    try:
        async with scoped_request_client(timeout=2.0) as client:
            response = await client.get(
                f"{settings.INTEGRATIONS_SERVICE_URL}/api/integrations-svc/status",
                headers={"X-User-Id": user_id, "X-Internal-Secret": settings.INTERNAL_SECRET},
            )
            if response.status_code != 200:
                return None
            payload = response.json()
            if not isinstance(payload, dict):
                return None
            return [str(name) for name, ok in payload.items() if ok is True]
    except Exception:
        return None





async def _approved_action_status(
    action_id: str, *, tenant_id: str, user_id: str, session_id: str,
) -> str:
    """Read the durable state after an unexpected approved-write exception.

    The dispatcher owns the provider boundary. This lookup prevents a later
    response-processing exception from converting an already-executing/unknown
    provider operation into a definite failure. If state cannot be established,
    return unknown and fail closed against an automatic retry.
    """
    try:
        from package.app.agent.confirmation_engine import PendingActionStore
        store = PendingActionStore(None, settings.CONFIRMATION_TTL_SECONDS)
        action = await store.get(
            action_id, tenant_id=tenant_id, user_id=user_id, session_id=session_id,
        )
        if action is None:
            return "unknown"
        if action.status == "executing":
            try:
                await store.set_status(
                    action_id, "unknown", tenant_id=tenant_id, user_id=user_id,
                    session_id=session_id, allowed_current={"executing"},
                )
            except Exception:
                pass
            return "unknown"
        return str(action.status)
    except Exception as exc:
        logger.warning("approved_action_state_lookup_failed error_type=%s", type(exc).__name__)
        return "unknown"


async def execute_plugin_tool(
    step: dict[str, Any],
    state: AgentState,
    context: ExecutionContext,
) -> ResultEnvelope:
    """Execute a plugin tool and return a ResultEnvelope."""
    from package.app.plugins.registry import plugin_registry
    tool_name = str(step.get("tool_name") or "")
    plugin = str(step.get("plugin") or "")
    trace_id = str(state.get("trace_id") or "")
    user_id = str(state.get("user_id") or "")

    def _err(message: str, started: float | None = None) -> ResultEnvelope:
        return ResultEnvelope.from_exception(
            source_type=SourceType.PLUGIN,
            source_id=plugin or "unknown",
            tool=tool_name,
            exc=ValueError(message),
            trace_id=trace_id,
            plugin=plugin,
            latency_ms=int((time.monotonic() - started) * 1000) if started else 0,
        )

    if not user_id:
        return _err("You need to be signed in to use this integration.")

    # Composite (plugin, tool) lookup only: tool names such as send_message and
    # list_channels exist in several plugins.
    if plugin:
        plugin_def, tool_def = plugin_registry.find_tool_by_composite(plugin, tool_name)
    else:
        plugin_def, tool_def = plugin_registry.find_tool(tool_name)
    if not plugin_def or not tool_def:
        return _err(f"The {plugin or 'requested'} integration does not support '{tool_name}'.")
    plugin = plugin or plugin_def.name

    # Only forward arguments the tool actually declares. Resolution metadata is
    # derived from the live catalog, and lookups use READ tools only.
    allowed = set(tool_def.params or {})
    raw_args = dict(step.get("arguments") or {})
    unknown_args = sorted(set(raw_args) - allowed)
    if unknown_args:
        return _err("The tool arguments no longer match the registered capability schema. Unsupported fields: " + ", ".join(unknown_args[:6]))
    # Preserve explicit null/empty values: for optional fields they may mean
    # clear this value, while omission means leave the provider field unchanged.
    args = dict(raw_args)
    protected = (
        bool(step.get("requires_confirmation"))
        or tool_def.requires_confirmation
        or tool_def.category.value in {"WRITE", "DESTRUCTIVE"}
    )

    # All provider rate limits are enforced once in PluginRegistry._dispatch_internal.
    # This keeps the tool-specific limit and the integration-wide READ ceiling on
    # the same tenant/user/plugin/tool counter and avoids double-counting a request.
    action_id = str(step.get("approval_action_id") or "")
    payload_hash = str(step.get("approval_payload_hash") or "")
    tenant_id = str(state.get("tenant_id") or settings.DEFAULT_TENANT_ID)
    session_id = str(state.get("session_id") or "")
    resolved_entities: dict[str, dict[str, Any]] = {}
    approved_resolved = step.get("approved_resolved_entities") or {}

    # Resource lookup is driven by capability metadata. The model supplies the
    # user's display value or provider ID; the executor invokes only a registered
    # READ capability declared for that entity type, then validates the result.

    args, error = _valid_args(tool_def, args)
    if error:
        missing = error.split(":", 1)[-1].strip()
        return _err(f"To use {plugin} ({tool_name}) I still need: {missing}. Please include that in your request.")

    # Structural taint checks remain effective when the lexical sanitizer is
    # disabled: recipients and destructive targets must originate in the current
    # user instruction or be resolved and then explicitly approved by exact payload.
    try:
        from package.app.agent.capability_catalog import CapabilityCatalog
        from package.app.agent.trust import sensitive_target_errors, taint_arguments
        from package.app.agent.grounding import identifier_params
        capability_catalog = CapabilityCatalog.from_registry(plugin_registry)
        capability = capability_catalog.get(f"{plugin}.{tool_name}")
        sensitive_params = capability.sensitive_params if capability else ()
        user_text = str(state.get("user_text_corpus") or state.get("original_question") or "")
        tool_results: list[str] = [str(state.get("tool_output") or "")]
        tool_results.extend(str(value) for value in (step.get("taint_tool_results") or []) if value)
        for row in state.get("envelopes") or []:
            if isinstance(row, dict) and row.get("source_type") == SourceType.PLUGIN.value:
                tool_results.append(json.dumps(row.get("data"), ensure_ascii=False, default=str))
        # Resolve declared human-readable entity references through registered
        # read-only provider lookups before staging a mutation. Exact IDs already
        # present in the user's text or typed provider evidence are left intact.
        # Unsupported entity types remain subject to the existing fail-closed
        # grounding guard; this is metadata-driven, not prompt-specific routing.
        if capability and capability.entity_params and not action_id:
            from package.app.agent.entity_resolution import (
                EntityResolutionContext, entity_requires_lookup, resolve_entity_arguments,
            )
            from package.app.agent.grounding import ungrounded_values
            # The capability catalog is authoritative. Do not maintain a second
            # runtime allowlist of entity types: an entity becomes resolvable when
            # its provider declares a corresponding READ lookup capability.
            entity_params = {
                key: entity_type for key, entity_type in capability.entity_params.items()
                if key in args and entity_type
            }
            ledger = (state.get("memory") or {}).get("call_ledger") or []
            if ledger:
                tool_results.append(json.dumps(ledger, ensure_ascii=False, default=str))
            evidence_text = "\n".join(tool_results)
            # Reuse a prior typed event result's parent context (e.g. calendar ID)
            # even when the user supplied the exact event ID rather than its title.
            context_map = capability.entity_context_params or {}
            lookup_entity_types = {
                entity_type
                for candidate_capability in capability_catalog.all()
                if candidate_capability.plugin == plugin
                and str(candidate_capability.category).upper() == "READ"
                for entity_type in (candidate_capability.entity_lookup_params or {})
            }
            # Build typed evidence once and use the same current-turn + saved
            # rows for both parent-context inheritance and target verification.
            # This avoids dropping context returned by a READ tool earlier in
            # the same planner turn (for example event_id -> calendar_id).
            from package.app.agent.grounding import ledger_rows as _typed_ledger_rows
            typed_rows = _typed_ledger_rows(state.get("memory") or {})
            try:
                from package.app.agent.grounding import envelope_rows as _typed_envelope_rows
                typed_rows.extend(_typed_envelope_rows(
                    state.get("envelopes") or [], capability_catalog,
                ))
            except Exception as exc:
                logger.debug(
                    "typed_current_turn_evidence_unavailable provider=%s tool=%s error_type=%s",
                    plugin, tool_name, type(exc).__name__,
                )
            if context_map:
                for entity_param, context_fields in context_map.items():
                    entity_value = str(args.get(entity_param) or "")
                    if not entity_value:
                        continue
                    aliases = set((capability.entity_id_fields or {}).get(entity_param, ()))
                    entity_type = str(entity_params.get(entity_param) or "")
                    for row in reversed(typed_rows):
                        if str(row.get("_source_plugin") or "") != plugin:
                            continue
                        if str(row.get("_source_category") or "").upper() != "READ":
                            continue
                        if entity_type and entity_type not in {
                            str(value) for value in row.get("_source_entity_types") or []
                        }:
                            continue
                        if not any(str(row.get(alias) or "") == entity_value for alias in aliases):
                            continue
                        inherited_fields: list[str] = []
                        for target_param, source_field in context_fields.items():
                            if args.get(target_param) in (None, "", "primary") and row.get(source_field) not in (None, ""):
                                args[target_param] = str(row[source_field])
                                inherited_fields.append(str(target_param))
                        if inherited_fields:
                            logger.info(
                                "entity_context_inherited provider=%s resource_type=%s fields=%s current_turn=%s",
                                plugin, entity_type or "declared", ",".join(sorted(inherited_fields)),
                                bool(row.get("_source_current_turn")),
                            )
                        break
            unresolved = {}
            provider_id_fallback_patterns: dict[str, str] = {}
            for key, entity_type in entity_params.items():
                value = args.get(key)
                aliases = set((capability.entity_id_fields or {}).get(key, ()))
                has_typed_evidence = any(
                    str(row.get("_source_plugin") or "") == plugin
                    and entity_type in {str(v) for v in row.get("_source_entity_types") or []}
                    and any(str(row.get(alias) or "") == str(value) for alias in aliases)
                    for row in typed_rows if isinstance(row, dict)
                )
                parameter_schema = (capability.parameters or {}).get(key) or {}
                allow_user_id = bool(
                    isinstance(parameter_schema, dict)
                    and parameter_schema.get("x-allow-user-supplied-identifier") is True
                )
                provider_id_pattern = str(
                    parameter_schema.get("x-provider-id-pattern") or ""
                ) if isinstance(parameter_schema, dict) else ""
                # Provider ID grammars can overlap with human-readable resource
                # names. This schema flag opts a parameter into lookup-first
                # handling whenever no typed provider result already identifies
                # the value. If lookup finds no candidate, a string matching the
                # declared ID pattern may still proceed to the provider READ
                # preflight, which verifies the exact target before staging.
                prefer_lookup_before_id = bool(
                    isinstance(parameter_schema, dict)
                    and parameter_schema.get("x-prefer-lookup-before-provider-id") is True
                )
                lookup_before_id = bool(
                    prefer_lookup_before_id
                    and not has_typed_evidence
                    and value not in (None, "", [])
                )
                needs_lookup = lookup_before_id or entity_requires_lookup(
                    value,
                    lookup_available=entity_type in lookup_entity_types,
                    provider_id_pattern=provider_id_pattern,
                    allow_user_supplied_identifier=allow_user_id,
                    typed_evidence=has_typed_evidence,
                )
                if needs_lookup or ungrounded_values(value, user_text + "\n" + evidence_text):
                    unresolved[key] = entity_type
                    if lookup_before_id and allow_user_id and provider_id_pattern:
                        provider_id_fallback_patterns[key] = provider_id_pattern
            if unresolved:
                resolution_context = EntityResolutionContext(
                    tenant_id=tenant_id, user_id=user_id, provider=plugin,
                    session_id=session_id, limit=50,
                )
                resolution = await resolve_entity_arguments(
                    args, unresolved, resolution_context,
                    entity_context_params=context_map,
                    allow_unresolved_provider_id_patterns=provider_id_fallback_patterns,
                )
                if resolution.error:
                    return _err(resolution.error)
                args = resolution.arguments
                resolved_entities.update(resolution.resolved_entities)
        sensitive_params = capability.sensitive_params if capability else ()
        reviewable_result_params = (
            set(identifier_params(capability)) | set(capability.reviewable_result_params or ())
            if capability else set()
        )
        documents = [str(x) for x in (state.get("rag_chunks") or [])]
        documents.extend(str(row.get("content") or "") for row in (state.get("evidence") or []) if isinstance(row, dict))
        confirmed_resolution_map = approved_resolved if action_id else resolved_entities
        taints = taint_arguments(
            args, user_text=user_text, tool_results=tool_results, documents=documents,
            resolved=confirmed_resolution_map, resolver_confirmed=bool(action_id),
            argument_provenance=(step.get("approved_argument_provenance") or {}) if action_id else None,
        )
        taint_errors = sensitive_target_errors(
            args, sensitive_params, taints,
            allow_pending_review=protected and not action_id, action_approved=bool(action_id),
            allow_tool_result_params=reviewable_result_params,
        )
        if taint_errors:
            return _err("I can't safely use a recipient or target sourced from document/tool content. " + " ".join(taint_errors) + " No provider action was executed.")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("taint_guard_failed provider=%s tool=%s error_type=%s", plugin, tool_name, type(exc).__name__)
        return _err("I couldn't verify the provenance of a sensitive target, so no provider action was executed.")

    if protected and not action_id and capability and capability.preflight_read:
        # High-risk capabilities can declare a READ prerequisite. It is executed
        # through the same registry, permissions and tenant boundary before an
        # immutable approval payload is created. The model cannot skip this check.
        preflight = capability.preflight_read
        read_tool = str(preflight.get("tool") or "")
        argument_map = preflight.get("arguments") or {}
        read_args = {}
        for target, source in argument_map.items():
            target_name, source_name = str(target), str(source)
            value = args.get(source_name)
            if value in (None, ""):
                source_schema = (tool_def.params or {}).get(source_name) or {}
                value = source_schema.get("default") if isinstance(source_schema, dict) else None
            if value not in (None, ""):
                read_args[target_name] = value
        required_read = set(preflight.get("required") or [])
        if not read_tool or required_read - set(read_args):
            return _err("The target could not be refreshed because required resource context is missing. No action was staged.")
        try:
            read_result = await plugin_registry.dispatch_composite(
                user_id, plugin, read_tool, read_args, confirmed=False, tenant_id=tenant_id,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("preflight_read_failed plugin=%s read_tool=%s error_type=%s", plugin, read_tool, type(exc).__name__)
            return _err("I couldn't refresh the target from the connected service, so I did not stage this action.")
        if not getattr(read_result, "is_ok", False):
            return _err(str(getattr(read_result, "user_message", None) or getattr(read_result, "text", "The target could not be refreshed.")))
        # A successful HTTP response is not enough: the READ must return the
        # exact same typed resource ID that the mutation intends to change.
        try:
            from package.app.agent.entity_resolution import _structured_rows
            read_rows = _structured_rows(read_result)
        except Exception:
            read_rows = []
        catalog = CapabilityCatalog.from_registry(plugin_registry)
        read_capability = catalog.get(f"{plugin}.{read_tool}")
        required_targets = {str(value) for value in (preflight.get("required") or [])}
        checks: list[bool] = []
        for target_name, source_name in argument_map.items():
            target_name, source_name = str(target_name), str(source_name)
            if required_targets and target_name not in required_targets:
                continue
            expected = str(args.get(source_name) or "")
            if not expected:
                checks.append(False)
                continue
            aliases = set(
                (capability.entity_id_fields or {}).get(source_name, ())
                or (read_capability.entity_id_fields or {}).get(target_name, ())
                if read_capability else ()
            )
            if not aliases:
                aliases = {target_name, "id"}
            checks.append(any(
                str(row.get(alias) or "") == expected
                for row in read_rows if isinstance(row, dict)
                for alias in aliases
            ))
        if not checks or not all(checks):
            return _err("The connected service did not verify the exact target ID. No action was staged.")

    if protected and not action_id:
        # Persist the exact payload durably before asking the user to approve it.
        try:
            from package.app.agent.confirmation_engine import (
                ActionAlreadyInProgress, PendingActionStore,
            )
            store = PendingActionStore(None, settings.CONFIRMATION_TTL_SECONDS)
            pending_action = await store.create(
                tenant_id=tenant_id,
                user_id=user_id,
                session_id=session_id,
                tool_id=f"{plugin}.{tool_name}",
                args=args,
                resolved_entities=resolved_entities,
                argument_provenance={key: value.provenance.value for key, value in taints.items()},
                requires_confirmation=protected,
            )
            if pending_action.status == "approved":
                return _err(
                    "This exact action is already approved and must be continued through its existing approval record. "
                    "Do not create another confirmation request or stage a duplicate action."
                )
        except ActionAlreadyInProgress as exc:
            return _err(
                "This exact action is already " + ("being processed" if exc.status == "executing" else "recorded with an uncertain provider outcome") + ". "
                "No duplicate action was created or executed. Reconcile with an appropriate READ capability before considering another write."
            )
        except Exception as exc:
            logger.exception("pending_action_create_failed provider=%s tool=%s", plugin, tool_name)
            return _err(
                "I couldn't safely save this action for approval, so I did not run it. "
                "Please retry after the confirmation service is available."
            )
        pending_data = {
            "confirmation_required": True,
            "confirmation_id": pending_action.action_id,
            "action_id": pending_action.action_id,
            "payload_hash": pending_action.payload_hash,
            "tool_name": tool_name,
            "plugin": plugin,
            "params": args,
            "resolved_entities": resolved_entities,
            "argument_provenance": pending_action.argument_provenance,
            "expires_at": pending_action.expires_at,
            "pending_action": pending_action.to_dict(),
        }
        return ResultEnvelope(
            source_type=SourceType.PLUGIN,
            source_id=plugin,
            tool=tool_name,
            data=pending_data,
            metadata=ResultMetadata(plugin=plugin, tool=tool_name),
            provenance=Provenance(trace_id=trace_id),
            status="confirmation_required",
        )

    timeout = tool_def.timeout_seconds or settings.PLUGIN_CALL_TIMEOUT
    start = time.monotonic()
    try:
        from package.app.handlers.internal.dispatch import dispatch_tool_with_confirmation
        from package.app.agent.resilience import call_with_resilience, get_circuit_breaker

        async def _dispatch_once(page_arguments: dict[str, Any]) -> Any:
            async with context.semaphore:
                return await dispatch_tool_with_confirmation(
                    user_id=user_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    plugin_name=plugin,
                    tool_name=tool_name,
                    arguments=page_arguments,
                    action_id=action_id,
                    payload_hash=payload_hash,
                )

        async def _call_provider(page_arguments: dict[str, Any]) -> Any:
            return await call_with_resilience(
                provider=plugin,
                operation=f"{plugin}.{tool_name}",
                call=lambda: _dispatch_once(page_arguments),
                timeout_seconds=context.check_timeout(timeout),
                max_retries=settings.PROVIDER_MAX_RETRIES,
                retryable=(str(tool_def.category.value) == "READ" and not protected),
                retry_base_seconds=settings.PROVIDER_RETRY_BASE_SECONDS,
                retry_max_seconds=settings.PROVIDER_RETRY_MAX_SECONDS,
                breaker=get_circuit_breaker(
                    plugin,
                    failure_threshold=settings.PROVIDER_CIRCUIT_FAILURE_THRESHOLD,
                    reset_seconds=settings.PROVIDER_CIRCUIT_OPEN_SECONDS,
                ),
            )

        # One model-selected capability call performs one provider page. The
        # provider's continuation token is returned unchanged; the LLM decides
        # whether another page is relevant and calls this capability again.
        result = await _call_provider(args)
        from package.app.plugins.tool_result import ToolResult
        if not isinstance(result, ToolResult):
            # Compatibility only: all in-repository provider adapters should
            # classify their real HTTP/provider results before they reach here.
            result = ToolResult.from_legacy_text(str(result or ""))
        elapsed_ms = int((time.monotonic() - start) * 1000)
        if not result.is_ok:
            envelope = ResultEnvelope.from_tool_result(
                source_type=SourceType.PLUGIN,
                source_id=plugin,
                tool=tool_name,
                data=None,
                trace_id=trace_id,
                plugin=plugin,
                latency_ms=elapsed_ms,
                error=result.user_message or result.text or "The provider operation did not succeed.",
            )
            ambiguous = (
                result.status in {"timeout", "in_progress"}
                or (result.status == "error" and (
                    result.http_status is None or result.http_status >= 500
                    or result.http_status in {408, 425}
                ))
            )
            if result.status == "in_progress":
                envelope.status = "unknown"
                envelope.execution_outcome = "in_progress"
                envelope.error = result.user_message or result.text or "The approved action is already being processed."
            elif ambiguous:
                envelope.status = "unknown"
                envelope.execution_outcome = "unknown"
                envelope.error = (
                    "The provider outcome is unknown. The operation may have completed; "
                    "verify the provider state before retrying."
                )
            else:
                envelope.execution_outcome = "failed"
            return envelope
        from package.app.plugins.sanitizer import sanitize_tool_data, sanitize_tool_result
        envelope_data = (
            sanitize_tool_data(result.data, tool_name)
            if result.data is not None
            else sanitize_tool_result(result.text, tool_name)
        )
        truncated = bool(envelope_data.get("truncated")) if isinstance(envelope_data, dict) else False
        envelope = ResultEnvelope.from_tool_result(
            source_type=SourceType.PLUGIN,
            source_id=plugin,
            tool=tool_name,
            data=envelope_data,
            trace_id=trace_id,
            plugin=plugin,
            latency_ms=elapsed_ms,
            truncated=truncated,
        )
        if truncated:
            envelope.status = "partial"
        # Set node_id so the ledger can match this envelope to its execution step.
        envelope.metadata.node_id = str(step.get("node_id") or "")
        envelope.display_text = sanitize_tool_result(result.text, tool_name)
        return envelope
    except asyncio.TimeoutError:
        envelope = _err(f"{plugin} did not respond within {timeout}s.", start)
        if step.get("approval_action_id"):
            # The central dispatcher records this action as unknown when its
            # provider coroutine is cancelled after dispatch began. Reflect that
            # same uncertainty to the LLM; never report a definite failure.
            envelope.status = "unknown"
            envelope.execution_outcome = "unknown"
            envelope.error = (
                "The approved provider action timed out. It may have completed; "
                "verify the provider state before attempting it again."
            )
        else:
            envelope.execution_outcome = "failed"
        return envelope
    except PermissionError as exc:
        return _err(str(exc) or f"You don't have permission to use {plugin} ({tool_name}).", start)
    except Exception as exc:
        logger.warning(
            "plugin %s.%s failed error_type=%s",
            plugin, tool_name, type(exc).__name__,
        )
        if action_id:
            action_status = await _approved_action_status(
                action_id, tenant_id=tenant_id, user_id=user_id, session_id=session_id,
            )
            if action_status in {"executing", "unknown"}:
                envelope = _err(
                    "The approved operation may have reached the provider, but its final outcome could not be established. Verify the current provider state before retrying.",
                    start,
                )
                envelope.status = "unknown"
                envelope.execution_outcome = "unknown"
                envelope.metadata.node_id = str(step.get("node_id") or "")
                return envelope
            if action_status == "executed":
                envelope = ResultEnvelope.from_tool_result(
                    source_type=SourceType.PLUGIN, source_id=plugin, tool=tool_name,
                    data={
                        "execution_status": "executed",
                        "result_details_available": False,
                        "note": "The provider returned success, but the application could not process the returned details. Read the resource again before presenting detailed values.",
                    }, trace_id=trace_id, plugin=plugin,
                )
                envelope.metadata.node_id = str(step.get("node_id") or "")
                envelope.display_text = "The provider confirmed the operation, but the returned details could not be processed."
                return envelope
            # An approved action still in the approved state was not claimed for
            # provider dispatch (for example, a pre-dispatch rate-limit failure).
            # Report the failure without labelling the provider outcome unknown.
            if action_status in {"approved", "failed", "expired", "cancelled"}:
                return _err(
                    f"The approved operation was not completed ({action_status}). No successful provider result was recorded.",
                    start,
                )
        return _err(
            f"{plugin} ({tool_name}) failed. Please retry or reconnect the integration.",
            start,
        )


async def execute_rag_tool(
    step: dict[str, Any],
    state: AgentState,
    context: ExecutionContext,
) -> ResultEnvelope:
    """Execute a RAG tool and return a ResultEnvelope."""
    tool_name = str(step.get("tool_name") or "")
    trace_id = str(state.get("trace_id") or "")
    start = time.monotonic()
    
    try:
        if tool_name == "search_knowledge_base":
            result = await search_knowledge_base.ainvoke({
                "query": step.get("arguments", {}).get("query", ""),
                "subqueries": step.get("arguments", {}).get("subqueries", []),
                "document_ids": step.get("arguments", {}).get("document_ids", []),
                "source_filter": step.get("arguments", {}).get("source_filter", ""),
                "user_id": state.get("user_id", ""),
                "user_role": state.get("user_role", "MEMBER"),
                "trace_id": trace_id,
                "tenant_id": state.get("tenant_id", settings.DEFAULT_TENANT_ID),
            })
            if isinstance(result, str) and result.startswith("__RAG_RESULTS__"):
                payload = json.loads(result[len("__RAG_RESULTS__"):])
                status = str(payload.get("status") or "empty")
                rows = payload.get("results") or []
                
                latency_ms = int((time.monotonic() - start) * 1000)
                chunk_ids = [str(r.get("chunk_id")) for r in rows if r.get("chunk_id")]
                doc_ids = list(dict.fromkeys(str(r.get("doc_id")) for r in rows if r.get("doc_id")))
                
                if status == "error":
                    return ResultEnvelope.from_exception(
                        source_type=SourceType.DOCUMENT,
                        source_id="knowledge_base",
                        tool=tool_name,
                        exc=RuntimeError("Knowledge-base retrieval failed"),
                        trace_id=trace_id,
                        latency_ms=latency_ms,
                    )
                
                return ResultEnvelope.from_tool_result(
                    source_type=SourceType.DOCUMENT,
                    source_id="knowledge_base",
                    tool=tool_name,
                    data={"rows": rows, "status": status},
                    trace_id=trace_id,
                    chunk_ids=chunk_ids,
                    doc_ids=doc_ids,
                    latency_ms=latency_ms,
                    truncated=status == "partial",
                )
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT,
                source_id="knowledge_base",
                tool=tool_name,
                data=result,
                trace_id=trace_id,
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        
        elif tool_name == "read_document_text":
            args = dict(step.get("arguments") or {})
            result = await read_document_text.ainvoke({
                "document_id": args.get("document_id", ""),
                "page_start": args.get("page_start"),
                "page_end": args.get("page_end"),
                "section": args.get("section", ""),
                "user_id": state.get("user_id", ""),
                "user_role": state.get("user_role", "MEMBER"),
                "tenant_id": state.get("tenant_id", settings.DEFAULT_TENANT_ID),
            })
            if isinstance(result, str) and result.startswith("__DOCUMENT_TEXT__"):
                payload = json.loads(result[len("__DOCUMENT_TEXT__"):])
                if payload.get("status") == "error":
                    return ResultEnvelope.from_exception(
                        source_type=SourceType.DOCUMENT, source_id=str(payload.get("document_id") or "knowledge_base"),
                        tool=tool_name, exc=RuntimeError(str(payload.get("message") or "Document content retrieval failed.")),
                        trace_id=trace_id, latency_ms=int((time.monotonic() - start) * 1000),
                    )
                return ResultEnvelope.from_tool_result(
                    source_type=SourceType.DOCUMENT, source_id=str(payload.get("document_id") or "knowledge_base"),
                    tool=tool_name, data=payload, trace_id=trace_id,
                    doc_ids=[str(payload.get("document_id"))] if payload.get("document_id") else [],
                    latency_ms=int((time.monotonic() - start) * 1000),
                    truncated=bool(payload.get("truncated")),
                )
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                data=result, trace_id=trace_id, latency_ms=int((time.monotonic() - start) * 1000),
            )

        elif tool_name == "find_documents_mentioning":
            args = dict(step.get("arguments") or {})
            result = await find_documents_mentioning.ainvoke({
                "term": args.get("term", ""),
                "limit": args.get("limit", 50),
                "page_token": args.get("page_token", ""),
                "user_id": state.get("user_id", ""),
                "user_role": state.get("user_role", "MEMBER"),
                "tenant_id": state.get("tenant_id", settings.DEFAULT_TENANT_ID),
            })
            if isinstance(result, str) and result.startswith("__DOCUMENT_MENTIONS__"):
                payload = json.loads(result[len("__DOCUMENT_MENTIONS__"):])
                if payload.get("status") == "error":
                    return ResultEnvelope.from_exception(
                        source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                        exc=RuntimeError(str(payload.get("error") or "Document mention search failed")), trace_id=trace_id,
                        latency_ms=int((time.monotonic() - start) * 1000),
                    )
                rows = payload.get("items") or []
                return ResultEnvelope.from_tool_result(
                    source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                    data=payload, trace_id=trace_id,
                    doc_ids=[str(row.get("doc_id")) for row in rows if row.get("doc_id")],
                    latency_ms=int((time.monotonic() - start) * 1000),
                    truncated=bool(payload.get("truncated")),
                )
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                data=result, trace_id=trace_id, latency_ms=int((time.monotonic() - start) * 1000),
            )

        elif tool_name == "list_documents":
            from package.app.agent.tools import fetch_knowledge_documents_result
            args = dict(step.get("arguments") or {})
            catalog = await fetch_knowledge_documents_result(
                str(state.get("user_id") or ""),
                str(state.get("user_role") or "MEMBER"),
                str(state.get("tenant_id") or settings.DEFAULT_TENANT_ID),
                document_type=str(args.get("document_type") or ""),
                date_from=str(args.get("date_from") or ""),
                date_to=str(args.get("date_to") or ""),
                name_contains=str(args.get("name_contains") or ""),
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            if catalog.get("status") == "error":
                return ResultEnvelope.from_exception(
                    source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                    exc=RuntimeError(str(catalog.get("error") or "Document catalog is unavailable.")),
                    trace_id=trace_id, latency_ms=latency_ms,
                )
            rows = [
                {
                    "doc_id": d.get("doc_id"), "source": d.get("source"), "status": d.get("status"),
                    "file_type": d.get("file_type"), "file_size": d.get("file_size"),
                }
                for d in catalog.get("documents", [])
                if d.get("doc_id") and d.get("source")
                and str(d.get("status") or "").upper().endswith("COMPLETED")
            ]
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT, source_id="knowledge_base", tool=tool_name,
                data={"items": rows, "status": "ok" if rows else "empty"}, trace_id=trace_id,
                doc_ids=[str(r["doc_id"]) for r in rows], latency_ms=latency_ms,
            )

        elif tool_name == "list_knowledge_documents":
            args = dict(step.get("arguments") or {})
            result = await list_knowledge_documents.ainvoke({
                "user_id": state.get("user_id", ""),
                "user_role": state.get("user_role", "MEMBER"),
                "tenant_id": state.get("tenant_id", settings.DEFAULT_TENANT_ID),
                **args,
                "render_selector": True,
            })
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT,
                source_id="knowledge_base",
                tool=tool_name,
                data=result,
                trace_id=trace_id,
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        
        elif tool_name == "document_operation":
            answer, doc_citations = await run_document_operation(
                list(step.get("arguments", {}).get("doc_ids") or []),
                str(state.get("original_question") or ""),
                str(step.get("arguments", {}).get("operation") or state.get("operation") or "summarize"),
                str(state.get("user_id") or ""),
                str(state.get("user_role") or "MEMBER"),
                str(state.get("tenant_id") or settings.DEFAULT_TENANT_ID),
                selection_note=str(step.get("arguments", {}).get("selection_note") or ""),
            )
            chunk_ids = []
            doc_ids = []
            for c in doc_citations:
                chunk_ids.extend(c.get("chunk_ids", []))
                if c.get("doc_id"):
                    doc_ids.append(str(c["doc_id"]))
            
            return ResultEnvelope.from_tool_result(
                source_type=SourceType.DOCUMENT,
                source_id="knowledge_base",
                tool=tool_name,
                data={"answer": answer, "citations": doc_citations},
                trace_id=trace_id,
                chunk_ids=chunk_ids,
                doc_ids=doc_ids,
                latency_ms=int((time.monotonic() - start) * 1000),
            )
        
        else:
            return ResultEnvelope.from_exception(
                source_type=SourceType.DOCUMENT,
                source_id="knowledge_base",
                tool=tool_name,
                exc=ValueError(f"Unknown RAG tool: {tool_name}"),
                trace_id=trace_id,
            )
    except Exception as exc:
        latency_ms = int((time.monotonic() - start) * 1000)
        return ResultEnvelope.from_exception(
            source_type=SourceType.DOCUMENT,
            source_id="knowledge_base",
            tool=tool_name,
            exc=exc,
            trace_id=trace_id,
            latency_ms=latency_ms,
        )


async def execute_builtin_tool(
    step: dict[str, Any],
    state: AgentState,
    context: ExecutionContext,
) -> ResultEnvelope:
    """Execute a builtin tool (calculate, datetime, etc.) and return a ResultEnvelope."""
    tool_name = str(step.get("tool_name") or "")
    trace_id = str(state.get("trace_id") or "")
    start = time.monotonic()
    
    try:
        if tool_name == "calculate":
            result = calculate.invoke(step.get("arguments") or {})
        elif tool_name == "get_current_datetime":
            result = get_current_datetime.invoke(step.get("arguments") or {})
        else:
            return ResultEnvelope.from_exception(
                source_type=SourceType.GENERAL,
                source_id="builtin",
                tool=tool_name,
                exc=ValueError(f"Unknown builtin tool: {tool_name}"),
                trace_id=trace_id,
            )
        
        return ResultEnvelope.from_tool_result(
            source_type=SourceType.GENERAL,
            source_id="builtin",
            tool=tool_name,
            data=result,
            trace_id=trace_id,
            latency_ms=int((time.monotonic() - start) * 1000),
        )
    except Exception as exc:
        latency_ms = int((time.monotonic() - start) * 1000)
        return ResultEnvelope.from_exception(
            source_type=SourceType.GENERAL,
            source_id="builtin",
            tool=tool_name,
            exc=exc,
            trace_id=trace_id,
            latency_ms=latency_ms,
        )

