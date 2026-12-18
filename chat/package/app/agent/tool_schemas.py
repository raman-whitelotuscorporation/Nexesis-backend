"""Runtime-generated OpenAI-style tool schemas.

The plugin registry is the single source of truth. Nothing in this module lists
plugin tool names: plugin tools are derived from ``CapabilityCatalog.from_registry``
and exposed as ``<plugin>__<tool>`` (OpenAI function names must match
``^[a-zA-Z0-9_-]{1,64}$``). The knowledge-base, builtin and control tools are the
in-process tools that live outside the plugin registry.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable

from package.app.agent.capability_catalog import Capability, CapabilityCatalog

_FUNCTION_NAME = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_FUNCTION_NAME = 64

KIND_PLUGIN = "plugin"
KIND_KB = "kb"
KIND_BUILTIN = "builtin"
KIND_CONTROL = "control"
KIND_PENDING_ACTION = "pending_action"
KIND_APPROVED_ACTION = "approved_action"

CONTROL_DOCUMENT_SELECTION = "request_document_selection"
APPROVE_PENDING_ACTION = "wl__approve_pending_action"
CANCEL_PENDING_ACTION = "wl__cancel_pending_action"
EXECUTE_APPROVED_ACTION = "wl__execute_approved_action"
CANCEL_APPROVED_ACTION = "wl__cancel_approved_action"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Maps a model-visible function name back to the executable tool."""
    fn_name: str
    kind: str
    category: str
    plugin: str = ""
    tool: str = ""
    requires_confirmation: bool = False
    entity_params: dict[str, str] | None = None
    entity_id_fields: dict[str, tuple[str, ...]] | None = None
    produces: tuple[str, ...] = ()
    pagination_token_params: tuple[str, ...] = ()
    pagination_state_params: tuple[str, ...] = ()
    result_collection_fields: tuple[str, ...] = ()
    operation_kind: str = ""
    operation_resource: str = ""

    @property
    def tool_id(self) -> str:
        return f"{self.plugin}.{self.tool}" if self.plugin else self.tool

    @property
    def is_protected(self) -> bool:
        return self.category in {"WRITE", "DESTRUCTIVE"}


def _function_name(plugin: str, tool: str, taken: set[str]) -> str:
    name = _FUNCTION_NAME.sub("_", f"{plugin}__{tool}")
    if len(name) > _MAX_FUNCTION_NAME:
        digest = hashlib.sha1(f"{plugin}.{tool}".encode("utf-8")).hexdigest()[:8]
        name = f"{name[:_MAX_FUNCTION_NAME - 9]}_{digest}"
    candidate, counter = name, 1
    while candidate in taken:
        suffix = f"_{counter}"
        candidate = name[:_MAX_FUNCTION_NAME - len(suffix)] + suffix
        counter += 1
    taken.add(candidate)
    return candidate


def _clean_schema(value: Any) -> Any:
    """Make a registry parameter schema acceptable to strict JSON-schema validators."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, child in value.items():
            if str(key).startswith("x-"):
                continue
            if key == "type" and child == "any":
                continue
            cleaned[key] = _clean_schema(child)
        return cleaned
    if isinstance(value, list):
        return [_clean_schema(item) for item in value]
    return value


def _plugin_function(
    capability: Capability, fn_name: str, *, requires_confirmation: bool = False,
    entity_lookup_capabilities: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    properties = {name: _clean_schema(spec if isinstance(spec, dict) else {}) for name, spec in capability.parameters.items()}
    # Expose the registered entity contract to the model in ordinary schema
    # descriptions. The source metadata remains declarative on ToolDefinition;
    # this does not select tools or impose a provider-specific workflow.
    operation_kind = str(getattr(capability, "operation_kind", "") or "").strip()
    operation_resource = str(getattr(capability, "operation_resource", "") or "").strip()
    if operation_kind and operation_resource:
        description = str(capability.description or "").strip()
        operation_note = (
            f" Registered CRUD operation: {operation_kind} resource type "
            f"'{operation_resource}'. Use this capability only when the user's intended "
            f"operation is {operation_kind}; do not substitute it for another CRUD operation."
        )
        capability_description = (description + operation_note).strip()
    else:
        capability_description = capability.description
    for parameter, entity_type in (capability.entity_params or {}).items():
        if parameter in properties and isinstance(properties[parameter], dict) and entity_type:
            current = str(properties[parameter].get("description") or "").strip()
            hint = f"Identifies a resource of declared type '{entity_type}'."
            if capability.category in {"WRITE", "DESTRUCTIVE"}:
                registered_schema = capability.parameters.get(parameter) or {}
                user_identifier_ok = (
                    isinstance(registered_schema, dict)
                    and registered_schema.get("x-allow-user-supplied-identifier") is True
                )
                lookup_tools = (entity_lookup_capabilities or {}).get(entity_type, ())
                if lookup_tools:
                    hint += (
                        f" Provider lookup capability: {', '.join(lookup_tools)}. Pass the user's display value or email; "
                        "the backend resolves it to a unique provider ID. Do not ask for an internal ID. "
                        "Ask the user only if the provider returns ambiguous or unverifiable candidates."
                    )
                else:
                    hint += f" Before modifying it, verify this exact identifier using a structured result from {capability.plugin} that declares resource type '{entity_type}'."
                if user_identifier_ok:
                    hint += " An exact provider identifier may also be supplied directly when it matches the provider ID format declared by this parameter."
            properties[parameter]["description"] = (current + " " + hint).strip()[:500]
    for parameter, parameter_schema in capability.parameters.items():
        if (parameter_schema.get("x-pagination-token") is True
                and parameter in properties and isinstance(properties[parameter], dict)):
            note = (
                " This is an opaque continuation token. Use only the token returned by a "
                "previous result of this same capability and query; the runtime validates its provenance."
            )
            properties[parameter]["description"] = (
                str(properties[parameter].get("description") or "Opaque continuation token.") + note
            )[:500]
    description = capability_description or capability.tool_id
    if capability.consumes:
        description += " Consumes registered resource type(s): " + ", ".join(capability.consumes) + "."
    if capability.produces:
        description += " Returns registered resource type(s): " + ", ".join(capability.produces) + "."
    if capability.category in {"WRITE", "DESTRUCTIVE"} or capability.requires_confirmation or requires_confirmation:
        description += (
            " The action is not executed immediately: it is stored and the user is asked to "
            "confirm the exact content first."
        )
    return {
        "type": "function",
        "function": {
            "name": fn_name,
            "description": description[:900],
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [name for name in capability.required if name in properties],
            },
        },
    }


def _fn(name: str, description: str, properties: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(required)},
        },
    }


def _in_process_tools() -> list[tuple[dict[str, Any], ToolSpec]]:
    """Knowledge-base, builtin and control tools (not plugins, so not in the registry)."""
    string = {"type": "string"}
    string_list = {"type": "array", "items": {"type": "string"}}
    entries: list[tuple[dict[str, Any], ToolSpec]] = [
        (_fn(
            "kb__search_knowledge_base",
            "Semantic search over the user's uploaded company documents. Returns cited passages.",
            {
                "query": {**string, "description": "What to look for, phrased as a self-contained search."},
                "subqueries": {**string_list, "description": "Optional extra phrasings for different aspects."},
                "document_ids": {**string_list, "description": "Restrict the search to these document ids."},
                "source_filter": {**string, "description": "Restrict the search to one document file name."},
            },
            ["query"],
        ), ToolSpec(
            "kb__search_knowledge_base", KIND_KB, "READ", tool="search_knowledge_base",
            produces=("knowledge_document",), result_collection_fields=("rows",),
        )),
        (_fn(
            "kb__read_document_text",
            "Read the text of one uploaded document by page range or section.",
            {
                "document_id": {**string, "description": "Id of a document returned by an earlier result.", "x-entity-type": "knowledge_document", "x-id-fields": ["doc_id", "document_id", "id"]},
                "page_start": {"type": "integer"},
                "page_end": {"type": "integer"},
                "section": string,
            },
            ["document_id"],
        ), ToolSpec(
            "kb__read_document_text", KIND_KB, "READ", tool="read_document_text",
            entity_params={"document_id": "knowledge_document"},
            entity_id_fields={"document_id": ("doc_id", "document_id", "id")},
            produces=("knowledge_document",),
        )),
        (_fn(
            "kb__find_documents_mentioning",
            "Find uploaded documents that contain an exact term, with hit counts per document.",
            {
                "term": string,
                "limit": {"type": "integer"},
                "page_token": {**string, "description": "Opaque continuation token from an earlier result of this tool."},
            },
            ["term"],
        ), ToolSpec(
            "kb__find_documents_mentioning", KIND_KB, "READ", tool="find_documents_mentioning",
            produces=("knowledge_document",), pagination_token_params=("page_token",),
            result_collection_fields=("items",),
        )),
        (_fn(
            "kb__list_documents",
            "List the uploaded documents the user can access, with their ids.",
            {
                "name_contains": string,
                "document_type": string,
                "date_from": {**string, "description": "ISO 8601 date."},
                "date_to": {**string, "description": "ISO 8601 date."},
            },
        ), ToolSpec(
            "kb__list_documents", KIND_KB, "READ", tool="list_documents",
            produces=("knowledge_document",), result_collection_fields=("items",),
        )),
        (_fn(
            "kb__document_operation",
            "Run a whole-document operation (summary, comparison, extraction) over selected documents.",
            {
                "doc_ids": {**string_list, "description": "Ids of the documents to process.", "x-entity-type": "knowledge_document", "x-id-fields": ["doc_id", "document_id", "id"]},
                "operation": {**string, "description": "The operation to perform, for example summarize or compare."},
            },
            ["doc_ids", "operation"],
        ), ToolSpec(
            "kb__document_operation", KIND_KB, "READ", tool="document_operation",
            entity_params={"doc_ids": "knowledge_document"},
            entity_id_fields={"doc_ids": ("doc_id", "document_id", "id")},
            produces=("knowledge_document",),
        )),
        (_fn(
            "calculate",
            "Evaluate safe arithmetic exactly.",
            {"expression": string},
            ["expression"],
        ), ToolSpec("calculate", KIND_BUILTIN, "UTILITY", tool="calculate")),
        (_fn(
            "get_current_datetime",
            "Return the current date and time in an IANA timezone.",
            {"timezone_name": {**string, "description": "IANA timezone name; defaults to the user's timezone."}},
        ), ToolSpec("get_current_datetime", KIND_BUILTIN, "UTILITY", tool="get_current_datetime")),
        (_fn(
            CONTROL_DOCUMENT_SELECTION,
            "Ask the user to pick one or more uploaded documents in the interface. Ends this turn.",
            {
                "prompt": {**string, "description": "Question shown above the document picker."},
                "operation": {**string, "description": "Operation to run on the chosen documents."},
                "action_label": {**string, "description": "Button label, for example Summarize or Compare."},
                "multi_select": {"type": "boolean"},
                "candidate_document_ids": {**string_list, "description": "Limit the picker to these ids."},
            },
            ["prompt", "operation"],
        ), ToolSpec(CONTROL_DOCUMENT_SELECTION, KIND_CONTROL, "READ", tool=CONTROL_DOCUMENT_SELECTION)),
    ]
    return entries


def build_action_control_specs(
    pending_action_ids: Iterable[str],
    approved_action_ids: Iterable[str],
) -> tuple[list[dict[str, Any]], dict[str, ToolSpec]]:
    """Build action controls from the exact action IDs in the current user/session scope.

    These are control-plane capabilities, not business workflow rules. The LLM
    chooses whether and which action to approve, cancel, or execute. The backend
    validates the chosen ID against the scoped immutable pending-action record.
    """
    pending = sorted({str(value) for value in pending_action_ids if str(value)})
    approved = sorted({str(value) for value in approved_action_ids if str(value)})
    tools: list[dict[str, Any]] = []
    specs: dict[str, ToolSpec] = {}
    if pending:
        action_schema = {
            "type": "string",
            "enum": pending,
            "description": "Exact pending action ID supplied in the current conversation context.",
        }
        for name, description in (
            (APPROVE_PENDING_ACTION,
             "Approve the exact pending action only when the user's latest message clearly authorizes its displayed payload. The user message and action details are context; interpret them semantically. Do not approve an action merely because the user asked an unrelated question."),
            (CANCEL_PENDING_ACTION,
             "Cancel the exact pending action when the user declines it or asks to change it. Cancellation does not execute or modify the provider resource."),
        ):
            tools.append(_fn(name, description, {"action_id": dict(action_schema)}, ["action_id"]))
            specs[name] = ToolSpec(name, KIND_PENDING_ACTION, "UTILITY", tool="approve" if name == APPROVE_PENDING_ACTION else "cancel")
    if approved:
        tools.append(_fn(
            CANCEL_APPROVED_ACTION,
            "Cancel an exact approved action that has not started executing. If execution is already in progress, the backend will reject cancellation. This does not modify the provider resource.",
            {"action_id": {
                "type": "string", "enum": approved,
                "description": "Exact action ID of a previously approved action that has not begun execution.",
            }},
            ["action_id"],
        ))
        specs[CANCEL_APPROVED_ACTION] = ToolSpec(
            CANCEL_APPROVED_ACTION, KIND_APPROVED_ACTION, "UTILITY", tool="cancel",
        )
        tools.append(_fn(
            EXECUTE_APPROVED_ACTION,
            "Execute an exact action that the user has already approved. Choose actions that advance the user's current objective. You may request multiple actions in the same response only when they are independent and do not require one another's results; otherwise execute the relevant action, inspect its result, and then decide what to do next. The stored provider, tool and arguments are immutable; you cannot change an approved payload. The backend revalidates each approval, identity, permission and payload before provider dispatch.",
            {"action_id": {
                "type": "string", "enum": approved,
                "description": "Exact action ID of a previously approved action.",
            }},
            ["action_id"],
        ))
        specs[EXECUTE_APPROVED_ACTION] = ToolSpec(
            EXECUTE_APPROVED_ACTION, KIND_APPROVED_ACTION, "UTILITY", tool="execute",
        )
    return tools, specs


def build_tool_specs(
    registry: Any,
    connected_plugins: Iterable[str] | None = None,
    *,
    allowed_tool_ids: set[str] | None = None,
    confirmation_required_tool_ids: set[str] | None = None,
    include_in_process: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, ToolSpec]]:
    """Return (OpenAI tool list, function-name -> ToolSpec).

    ``connected_plugins=None`` means connectivity is unknown: no plugin is hidden, and
    the executor still enforces the live connection check on every call.
    """
    connected = None if connected_plugins is None else {str(name) for name in connected_plugins}
    catalog = CapabilityCatalog.from_registry(registry)
    confirmation_required = confirmation_required_tool_ids or set()
    taken: set[str] = {entry[1].fn_name for entry in _in_process_tools()}
    tools: list[dict[str, Any]] = []
    specs: dict[str, ToolSpec] = {}
    # Index lookup support from provider-owned READ metadata. This is used only
    # to explain resolvable inputs to the model; runtime lookup is independently
    # enforced from the same capability catalog.
    lookup_index: dict[tuple[str, str], list[str]] = {}
    for candidate in catalog.all():
        if str(candidate.category).upper() != "READ":
            continue
        # In enforced routing, only mention lookup tools that are actually in
        # this turn's permission-filtered shortlist. Advertising every lookup
        # from the full registry defeats schema reduction even when those tools
        # are not callable by the planner.
        if allowed_tool_ids is not None and candidate.tool_id not in allowed_tool_ids:
            continue
        for entity_type in (candidate.entity_lookup_params or {}):
            lookup_index.setdefault((candidate.plugin, entity_type), []).append(candidate.name)
    for capability in catalog.all():
        if connected is not None and capability.plugin not in connected:
            continue
        if allowed_tool_ids is not None and capability.tool_id not in allowed_tool_ids:
            continue
        fn_name = _function_name(capability.plugin, capability.name, taken)
        needs_confirmation = (
            capability.requires_confirmation
            or str(capability.category).upper() in {"WRITE", "DESTRUCTIVE"}
            or capability.tool_id in confirmation_required
        )
        lookup_capabilities = {
            entity_type: tuple(names)
            for (provider, entity_type), names in lookup_index.items()
            if provider == capability.plugin
        }
        tools.append(_plugin_function(
            capability, fn_name, requires_confirmation=needs_confirmation,
            entity_lookup_capabilities=lookup_capabilities,
        ))
        specs[fn_name] = ToolSpec(
            fn_name=fn_name, kind=KIND_PLUGIN, category=str(capability.category).upper(),
            plugin=capability.plugin, tool=capability.name,
            requires_confirmation=needs_confirmation,
            entity_params=dict(capability.entity_params or {}),
            entity_id_fields={name: tuple(fields) for name, fields in (capability.entity_id_fields or {}).items()},
            produces=tuple(capability.produces or ()),
            pagination_token_params=tuple(
                name for name, schema in capability.parameters.items()
                if isinstance(schema, dict) and schema.get("x-pagination-token") is True
            ),
            pagination_state_params=tuple(
                name for name, schema in capability.parameters.items()
                if isinstance(schema, dict) and schema.get("x-pagination-state") is True
            ),
            result_collection_fields=tuple(
                str(field) for field in (capability.result_schema or {}).get("x-row-collections", [])
                if isinstance(field, str) and field
            ) if isinstance(capability.result_schema, dict) else (),
            operation_kind=capability.operation_kind,
            operation_resource=capability.operation_resource,
        )
    if include_in_process:
        for schema, spec in _in_process_tools():
            tools.append(schema)
            specs[spec.fn_name] = spec
    return tools, specs
