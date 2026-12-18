"""Schema-derived capability catalog for registered plugin tools.

The catalog deliberately reads ToolDefinition instances from the live registry. It
must not maintain a second list of provider tools or tool argument aliases.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class Capability:
    tool_id: str
    plugin: str
    name: str
    description: str
    category: str
    parameters: dict[str, Any]
    required: tuple[str, ...]
    requires_confirmation: bool
    requires_auth: bool
    rate_limit: int
    timeout_seconds: int
    supports_pagination: bool | None = None
    result_schema: dict[str, Any] | None = None
    consumes: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    entity_params: dict[str, str] | None = None
    entity_id_fields: dict[str, tuple[str, ...]] | None = None
    entity_lookup_params: dict[str, str] | None = None
    entity_context_params: dict[str, dict[str, str]] | None = None
    preflight_read: dict[str, Any] | None = None
    sensitive_params: tuple[str, ...] = ()
    reviewable_result_params: tuple[str, ...] = ()
    binding_allowlist: tuple[str, ...] = ()
    operation_kind: str = ""
    operation_resource: str = ""

    @property
    def side_effect_level(self) -> str:
        return self.category

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "plugin": self.plugin,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "parameters": self.parameters,
            "required": list(self.required),
            "side_effect_level": self.side_effect_level,
            "requires_confirmation": self.requires_confirmation,
            "requires_auth": self.requires_auth,
            "rate_limit": self.rate_limit,
            "timeout_seconds": self.timeout_seconds,
            "supports_pagination": self.supports_pagination,
            "result_schema": self.result_schema,
            "consumes": list(self.consumes),
            "produces": list(self.produces),
            "entity_params": dict(self.entity_params or {}),
            "entity_id_fields": {name: list(fields) for name, fields in (self.entity_id_fields or {}).items()},
            "entity_lookup_params": dict(self.entity_lookup_params or {}),
            "entity_context_params": {name: dict(fields) for name, fields in (self.entity_context_params or {}).items()},
            "preflight_read": dict(self.preflight_read or {}),
            "sensitive_params": list(self.sensitive_params),
            "reviewable_result_params": list(self.reviewable_result_params),
            "binding_allowlist": list(self.binding_allowlist),
            "operation_kind": self.operation_kind,
            "operation_resource": self.operation_resource,
        }


# Parameter annotations are part of the capability schema, not prompt heuristics.
# They let the executor resolve names to IDs and enforce target provenance.
# Parameter descriptions are generic schema enrichment only. Security, entity
# provenance, result shapes and binding permissions are declared on each live
# ToolDefinition/JSON-Schema parameter, never in provider/tool-name lookup tables.
class CapabilityCatalog:
    """Index tool definitions by stable ``plugin.tool`` identifier."""

    def __init__(self, capabilities: Iterable[Capability] = ()) -> None:
        index: dict[str, Capability] = {}
        for capability in capabilities:
            if capability.tool_id in index:
                raise ValueError(f"Duplicate capability ID: {capability.tool_id}")
            index[capability.tool_id] = capability
        self._index = index

    @classmethod
    def from_registry(cls, registry: Any) -> "CapabilityCatalog":
        capabilities: list[Capability] = []
        plugins = getattr(registry, "all_plugins", [])
        for plugin in plugins:
            definitions = list(plugin.get_tools())
            read_definitions = {
                str(item.name): item for item in definitions
                if str(getattr(item.category, "value", "")).upper() == "READ"
            }
            read_tool_names = set(read_definitions)
            for definition in definitions:
                raw_params = getattr(definition, "params", {}) or {}
                if not isinstance(raw_params, dict):
                    raise ValueError(
                        f"Invalid capability schema for {plugin.name}.{definition.name}: params must be an object"
                    )
                params: dict[str, Any] = {}
                for parameter_name, parameter_spec in raw_params.items():
                    if not isinstance(parameter_spec, dict):
                        raise ValueError(
                            f"Invalid parameter schema for {plugin.name}.{definition.name}.{parameter_name}"
                        )
                    params[str(parameter_name)] = dict(parameter_spec)

                required = tuple(str(v) for v in (definition.required_params or []))
                unknown_required = sorted(set(required) - set(params))
                if unknown_required:
                    raise ValueError(
                        f"Invalid required parameters for {plugin.name}.{definition.name}: {unknown_required}"
                    )

                category = str(definition.category.value).upper()
                if category not in {"READ", "WRITE", "DESTRUCTIVE", "UTILITY"}:
                    raise ValueError(
                        f"Invalid capability category for {plugin.name}.{definition.name}: {category}"
                    )

                # Parameter metadata is owned by the registered capability. Schema
                # extensions are supported so plugins do not need parallel maps.
                declared_entity_params = dict(getattr(definition, "entity_params", {}) or {})
                entity_params: dict[str, str] = {}
                for name, entity_type in declared_entity_params.items():
                    name = str(name)
                    entity_type = str(entity_type or "").strip()
                    if name not in params or not entity_type:
                        raise ValueError(
                            f"Invalid entity parameter metadata for {plugin.name}.{definition.name}.{name}"
                        )
                    entity_params[name] = entity_type
                declared_id_fields = dict(getattr(definition, "entity_id_fields", {}) or {})
                entity_id_fields: dict[str, tuple[str, ...]] = {}
                for name, fields in declared_id_fields.items():
                    name = str(name)
                    aliases = tuple(str(field).strip() for field in fields) if isinstance(fields, (list, tuple)) else ()
                    if name not in params or not aliases or any(not alias for alias in aliases):
                        raise ValueError(
                            f"Invalid entity ID aliases for {plugin.name}.{definition.name}.{name}"
                        )
                    entity_id_fields[name] = aliases

                entity_lookup_params = {
                    str(entity_type): str(param)
                    for entity_type, param in dict(getattr(definition, "entity_lookup_params", {}) or {}).items()
                }
                if entity_lookup_params and category != "READ":
                    raise ValueError(f"Entity lookup metadata is only valid on READ tools: {plugin.name}.{definition.name}")
                for entity_type, query_param in entity_lookup_params.items():
                    if not entity_type or query_param not in params:
                        raise ValueError(f"Invalid entity lookup metadata for {plugin.name}.{definition.name}.{entity_type}")

                entity_context_params: dict[str, dict[str, str]] = {}
                for entity_param, context_map in dict(getattr(definition, "entity_context_params", {}) or {}).items():
                    entity_param = str(entity_param)
                    if entity_param not in entity_params or not isinstance(context_map, dict):
                        raise ValueError(f"Invalid entity context metadata for {plugin.name}.{definition.name}.{entity_param}")
                    normalised_map = {str(target): str(source) for target, source in context_map.items()}
                    if any(target not in params or not source for target, source in normalised_map.items()):
                        raise ValueError(f"Invalid entity context fields for {plugin.name}.{definition.name}.{entity_param}")
                    entity_context_params[entity_param] = normalised_map

                preflight_read = dict(getattr(definition, "preflight_read", {}) or {})
                if preflight_read:
                    read_tool = str(preflight_read.get("tool") or "")
                    argument_map = preflight_read.get("arguments") or {}
                    if category == "READ" or read_tool not in read_tool_names or not isinstance(argument_map, dict) or not argument_map:
                        raise ValueError(f"Invalid preflight READ metadata for {plugin.name}.{definition.name}")
                    read_params = dict(getattr(read_definitions[read_tool], "params", {}) or {})
                    if any(
                        str(source) not in params or str(target) not in read_params
                        for target, source in argument_map.items()
                    ):
                        raise ValueError(f"Invalid preflight argument mapping for {plugin.name}.{definition.name}")
                    required_read = set(str(value) for value in (preflight_read.get("required") or []))
                    if not required_read.issubset(set(str(target) for target in argument_map)):
                        raise ValueError(f"Invalid required preflight parameters for {plugin.name}.{definition.name}")

                sensitive_params = set(str(v) for v in (getattr(definition, "sensitive_params", []) or []))
                reviewable_result_params = set(
                    str(v) for v in (getattr(definition, "reviewable_result_params", []) or [])
                )
                binding_allowlist = set(str(v) for v in (getattr(definition, "binding_allowlist", []) or []))
                unknown_sensitive = sensitive_params - set(params)
                unknown_reviewable = reviewable_result_params - set(params)
                unknown_bindings = binding_allowlist - set(params)
                if unknown_sensitive or unknown_reviewable or unknown_bindings:
                    raise ValueError(
                        f"Invalid capability metadata for {plugin.name}.{definition.name}: "
                        f"unknown sensitive parameters={sorted(unknown_sensitive)}, "
                        f"unknown reviewable-result parameters={sorted(unknown_reviewable)}, "
                        f"unknown binding parameters={sorted(unknown_bindings)}"
                    )
                for name, spec in params.items():
                    entity_type = str(spec.get("x-entity-type") or "").strip()
                    if entity_type:
                        entity_params[name] = entity_type
                    elif "x-entity-type" in spec:
                        raise ValueError(
                            f"Invalid x-entity-type for {plugin.name}.{definition.name}.{name}"
                        )
                    aliases = spec.get("x-id-fields")
                    if aliases is not None:
                        if not isinstance(aliases, list) or not aliases or any(
                            not isinstance(field, str) or not field.strip() for field in aliases
                        ):
                            raise ValueError(
                                f"Invalid x-id-fields for {plugin.name}.{definition.name}.{name}"
                            )
                        entity_id_fields[name] = tuple(aliases)
                    provider_id_pattern = spec.get("x-provider-id-pattern")
                    if provider_id_pattern is not None:
                        if not isinstance(provider_id_pattern, str) or not provider_id_pattern:
                            raise ValueError(f"Invalid x-provider-id-pattern for {plugin.name}.{definition.name}.{name}")
                        try:
                            re.compile(provider_id_pattern)
                        except re.error as exc:
                            raise ValueError(f"Invalid x-provider-id-pattern for {plugin.name}.{definition.name}.{name}") from exc
                    # Explicit schema metadata wins over conventional naming.
                    # In particular, parent/context identifiers (for example a
                    # calendar_id paired with an event_id) may intentionally be
                    # marked x-identifier:false so they are not treated as the
                    # protected mutation target. x-sensitive remains independent
                    # and always takes precedence.
                    if (
                        spec.get("x-sensitive") is True
                        or (
                            spec.get("x-identifier") is not False
                            and (spec.get("x-identifier") is True or entity_type)
                        )
                    ):
                        sensitive_params.add(name)
                    if spec.get("x-reviewable-result") is True:
                        reviewable_result_params.add(name)
                    if spec.get("x-bindable") is True:
                        binding_allowlist.add(name)

                # Mutating capabilities must declare the type and result aliases
                # of every conventional resource identifier. This is a schema
                # integrity rule, not a provider/tool routing table.
                if category in {"WRITE", "DESTRUCTIVE"}:
                    for name, spec in params.items():
                        identifier = (
                            name.endswith(("_id", "_ids", "_key"))
                            or spec.get("x-identifier") is True
                            or name in entity_params
                        )
                        if not identifier or spec.get("x-identifier") is False:
                            continue
                        if name not in entity_params:
                            raise ValueError(
                                f"Mutating capability {plugin.name}.{definition.name} must declare "
                                f"the resource type for identifier parameter '{name}'"
                            )
                        if name not in entity_id_fields:
                            raise ValueError(
                                f"Mutating capability {plugin.name}.{definition.name} must declare "
                                f"result ID aliases for identifier parameter '{name}'"
                            )

                # Conventional identifier-shaped fields are retained and grounded
                # generically, but resource type/provenance still comes from the
                # parameter declaration and provider result—not from a tool-name map.
                for name, spec in params.items():
                    schema = spec if isinstance(spec, dict) else {}
                    if (
                        name.endswith(("_id", "_ids", "_key"))
                        and schema.get("x-identifier") is not False
                        and schema.get("x-pagination-token") is not True
                        and schema.get("x-pagination-state") is not True
                    ):
                        sensitive_params.add(name)

                # Pagination is opt-in metadata on the registered capability.
                # A parameter merely named `page_token` is not proof that the
                # provider supports continuation (for example, Gmail labels).
                pagination = any(
                    isinstance(spec, dict)
                    and (spec.get("x-pagination-token") is True or spec.get("x-pagination-state") is True)
                    for spec in params.values()
                )
                operation_kind = str(getattr(definition, "operation_kind", "") or "").strip().lower()
                operation_resource = str(getattr(definition, "operation_resource", "") or "").strip()
                if operation_kind and operation_kind not in {"create", "update", "delete"}:
                    raise ValueError(
                        f"Invalid operation_kind for {plugin.name}.{definition.name}: {operation_kind}"
                    )
                if operation_kind and not operation_resource:
                    raise ValueError(
                        f"CRUD capability {plugin.name}.{definition.name} must declare operation_resource"
                    )
                if operation_resource and not operation_kind:
                    raise ValueError(
                        f"CRUD capability {plugin.name}.{definition.name} must declare operation_kind"
                    )
                if operation_kind and category not in {"WRITE", "DESTRUCTIVE"}:
                    raise ValueError(
                        f"CRUD capability {plugin.name}.{definition.name} must be a mutating capability"
                    )

                result_schema = getattr(definition, "result_schema", None)
                if result_schema is not None:
                    if not isinstance(result_schema, dict):
                        raise ValueError(
                            f"Invalid result schema for {plugin.name}.{definition.name}: expected an object"
                        )
                    row_fields = result_schema.get("x-row-collections")
                    if row_fields is not None and (
                        not isinstance(row_fields, list)
                        or not row_fields
                        or any(not isinstance(field, str) or not field.strip() for field in row_fields)
                    ):
                        raise ValueError(
                            f"Invalid x-row-collections metadata for {plugin.name}.{definition.name}"
                        )
                if not result_schema and pagination:
                    result_schema = {
                        "type": "object",
                        "properties": {
                            "items": {"type": "array", "items": {"type": "object"}},
                            "total_known": {"type": ["integer", "null"]},
                            "next_page_token": {"type": ["string", "null"]},
                            "truncated": {"type": "boolean"},
                        },
                    }
                capabilities.append(Capability(
                    tool_id=f"{plugin.name}.{definition.name}",
                    plugin=str(plugin.name),
                    name=str(definition.name),
                    description=str(definition.description),
                    category=category,
                    parameters=params,
                    required=required,
                    requires_confirmation=bool(definition.requires_confirmation),
                    requires_auth=bool(definition.requires_auth),
                    rate_limit=int(definition.rate_limit),
                    timeout_seconds=int(definition.timeout_seconds),
                    supports_pagination=(
                        getattr(definition, "supports_pagination", None)
                        if getattr(definition, "supports_pagination", None) is not None
                        else pagination
                    ),
                    result_schema=result_schema,
                    consumes=tuple(dict.fromkeys(
                        [str(value) for value in (getattr(definition, "consumes", []) or []) if str(value)]
                        or list(entity_params.values())
                    )),
                    produces=tuple(dict.fromkeys(
                        str(value) for value in (getattr(definition, "produces", []) or []) if str(value)
                    )),
                    entity_params=entity_params,
                    entity_id_fields=entity_id_fields,
                    entity_lookup_params=entity_lookup_params,
                    entity_context_params=entity_context_params,
                    preflight_read=preflight_read,
                    sensitive_params=tuple(sorted(name for name in sensitive_params if name in params)),
                    reviewable_result_params=tuple(sorted(name for name in reviewable_result_params if name in params)),
                    binding_allowlist=tuple(sorted(name for name in binding_allowlist if name in params)),
                    operation_kind=operation_kind,
                    operation_resource=operation_resource,
                ))
        return cls(capabilities)

    def __contains__(self, tool_id: str) -> bool:
        return tool_id in self._index

    def get(self, tool_id: str) -> Capability | None:
        return self._index.get(str(tool_id or "").strip())

    def all(self) -> list[Capability]:
        return [self._index[k] for k in sorted(self._index)]

    def for_plugins(self, plugin_names: Iterable[str]) -> list[Capability]:
        names = {str(n) for n in plugin_names}
        return [cap for cap in self.all() if cap.plugin in names]

    def validate_arguments(
        self,
        tool_id: str,
        arguments: Any,
        *,
        allow_missing_required: bool = True,
    ) -> list[str]:
        capability = self.get(tool_id)
        if capability is None:
            return [f"Unknown tool ID '{tool_id}'. Select a tool from the capability catalog."]
        if not isinstance(arguments, dict):
            return ["Tool arguments must be a JSON object."]

        errors: list[str] = []
        allowed = set(capability.parameters)
        for key in arguments:
            if key not in allowed:
                errors.append(f"Unsupported argument '{key}' for {tool_id}.")
        if not allow_missing_required:
            for name in capability.required:
                if arguments.get(name) in (None, "", []):
                    errors.append(f"Required argument '{name}' is missing for {tool_id}.")
        for key, value in arguments.items():
            if key in capability.parameters:
                errors.extend(_validate_value(f"{tool_id}.{key}", value, capability.parameters[key]))
        return errors

    def signature_text(self, plugin_names: Iterable[str] | None = None) -> str:
        """One line per tool: id(param*:type|enum...) [WRITE] - short description.

        Keeps everything a planner cannot guess (exact tool id, parameter names,
        required marks, enum values, write/confirmation flag) at roughly a quarter
        of the size of the full JSON schema.
        """
        caps = self.all() if plugin_names is None else self.for_plugins(plugin_names)
        lines: list[str] = []
        for cap in caps:
            params: list[str] = []
            for name, spec in cap.parameters.items():
                kind = str(spec.get("type", "any")) if isinstance(spec, dict) else "any"
                if isinstance(spec, dict) and isinstance(spec.get("enum"), list) and spec["enum"]:
                    kind = "|".join(str(v) for v in spec["enum"][:8])
                params.append(f"{name}{'*' if name in cap.required else ''}:{kind}")
            flag = ""
            if cap.requires_confirmation:
                flag = " [WRITE: needs confirmation]"
            elif str(cap.category).upper() != "READ":
                flag = f" [{str(cap.category).upper()}]"
            lines.append(f"{cap.tool_id}({', '.join(params)}){flag} - {(cap.description or '')[:110]}".rstrip(" -"))
        return "\n".join(lines)

    def prompt_text(self, plugin_names: Iterable[str] | None = None, *, max_chars: int = 14000) -> str:
        """Return a compact valid JSON catalog without dropping registered tools.

        ``max_chars`` is a soft target. If the descriptive representation is too
        large, compact mode shortens descriptions and enums but retains the semantic
        description of every tool and parameter. It never truncates JSON or silently
        omits tools, because an incomplete catalog would make registered capabilities
        unreachable to the planner.
        """
        caps = self.all() if plugin_names is None else self.for_plugins(plugin_names)

        def records(compact: bool) -> list[dict[str, Any]]:
            output: list[dict[str, Any]] = []
            for cap in caps:
                parameters: dict[str, Any] = {}
                for name, spec in cap.parameters.items():
                    if compact:
                        # Compact mode may shorten prose, but must retain semantic
                        # descriptions. Removing every description makes tool IDs
                        # opaque and recreates the lexical-routing failure this catalog
                        # is intended to avoid.
                        entry: dict[str, Any] = {"type": spec.get("type", "any")}
                        if spec.get("description"):
                            entry["description"] = str(spec["description"])[:80]
                        if isinstance(spec.get("enum"), list):
                            entry["enum"] = spec["enum"][:8]
                        parameters[name] = entry
                    else:
                        parameters[name] = {
                            "type": spec.get("type", "any"),
                            **({"description": str(spec["description"])[:100]} if spec.get("description") else {}),
                            **({"enum": spec["enum"][:8]} if isinstance(spec.get("enum"), list) else {}),
                            # x- extension keys are stripped from prompt rendering to avoid token bloat.
                        }
                        parameters[name] = {k: v for k, v in parameters[name].items() if not k.startswith("x-")}
                record = {
                    "tool_id": cap.tool_id,
                    "category": cap.category,
                    "parameters": parameters,
                    "required": list(cap.required),
                    "requires_confirmation": cap.requires_confirmation,
                    "entity_params": dict(cap.entity_params or {}),
                    "sensitive_params": list(cap.sensitive_params),
                }
                if cap.description:
                    record["description"] = cap.description[:120 if compact else 160]
                output.append(record)
            return output

        import json
        expanded = json.dumps(records(compact=False), ensure_ascii=False, separators=(",", ":"))
        if len(expanded) <= max_chars:
            return expanded
        compact = json.dumps(records(compact=True), ensure_ascii=False, separators=(",", ":"))
        # Do not truncate even when the compact catalog remains over budget. The
        # caller may choose to split planning into stages; validity and reachability
        # take precedence over a hard character cap.
        return compact


def _validate_value(path: str, value: Any, schema: Any) -> list[str]:
    """Validate the JSON-Schema constraints used by registered plugin tools."""
    if not isinstance(schema, dict):
        return []
    expected = schema.get("type")
    errors: list[str] = []
    if expected is not None:
        accepted_types = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, item) for item in accepted_types):
            errors.append(f"{path} must be one of the types {accepted_types}.")
            return errors

    if schema.get("format") == "timezone" and value not in (None, ""):
        from sharedlib.timezones import validate_timezone
        try:
            validate_timezone(str(value))
        except ValueError as exc:
            errors.append(f"{path}: {exc}")
    elif schema.get("format") == "date-time" and value not in (None, ""):
        from datetime import datetime
        try:
            datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            errors.append(f"{path} must be an ISO 8601 date-time.")
    elif schema.get("format") == "date" and value not in (None, ""):
        from datetime import date
        try:
            date.fromisoformat(str(value))
        except ValueError:
            errors.append(f"{path} must be an ISO 8601 date.")
    elif schema.get("format") == "email" and value not in (None, ""):
        from email.utils import parseaddr
        rendered = str(value)
        address = parseaddr(rendered)[1]
        if not address or "@" not in address or address.startswith("@") or address.endswith("@"):
            errors.append(f"{path} must be a valid email address.")

    if "enum" in schema and value not in schema["enum"]:
        allowed = list(schema["enum"])[:12]
        errors.append(f"{path} must be one of {allowed}; got {str(value)[:40]!r}.")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path} must equal the declared constant.")

    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            errors.append(f"{path} must contain at least {schema['minLength']} characters.")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            errors.append(f"{path} must contain no more than {schema['maxLength']} characters.")
        if schema.get("pattern"):
            import re
            try:
                if re.search(str(schema["pattern"]), value) is None:
                    errors.append(f"{path} does not match the required format.")
            except re.error:
                errors.append(f"{path} has an invalid registered schema pattern.")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            errors.append(f"{path} must be a finite number.")
            return errors
        for key, compare, label in (("minimum", lambda a, b: a >= b, "at least"),
                                    ("maximum", lambda a, b: a <= b, "at most"),
                                    ("exclusiveMinimum", lambda a, b: a > b, "greater than"),
                                    ("exclusiveMaximum", lambda a, b: a < b, "less than")):
            bound = schema.get(key)
            if isinstance(bound, (int, float)) and not isinstance(bound, bool) and not compare(value, bound):
                errors.append(f"{path} must be {label} {bound}.")

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if isinstance(properties, dict):
            if schema.get("additionalProperties") is False:
                for key in value:
                    if key not in properties:
                        errors.append(f"{path}.{key} is not allowed.")
            for key, child_value in value.items():
                if key in properties:
                    errors.extend(_validate_value(f"{path}.{key}", child_value, properties[key]))
        if isinstance(schema.get("minProperties"), int) and len(value) < schema["minProperties"]:
            errors.append(f"{path} must contain at least {schema['minProperties']} properties.")
        if isinstance(schema.get("maxProperties"), int) and len(value) > schema["maxProperties"]:
            errors.append(f"{path} must contain no more than {schema['maxProperties']} properties.")
        for key in schema.get("required", []) or []:
            if value.get(key) in (None, "", []):
                errors.append(f"{path}.{key} is required.")
    if isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            errors.append(f"{path} must contain at least {schema['minItems']} items.")
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            errors.append(f"{path} must contain no more than {schema['maxItems']} items.")
        if schema.get("uniqueItems"):
            rendered = [json.dumps(item, sort_keys=True, default=str) for item in value]
            if len(rendered) != len(set(rendered)):
                errors.append(f"{path} must not contain duplicate items.")
        if isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                errors.extend(_validate_value(f"{path}[{index}]", item, schema["items"]))

    for combinator in ("allOf",):
        for branch in schema.get(combinator) or []:
            errors.extend(_validate_value(path, value, branch))
    for combinator in ("anyOf", "oneOf"):
        branches = schema.get(combinator) or []
        if branches:
            matches = [not _validate_value(path, value, branch) for branch in branches]
            valid_count = sum(matches)
            valid = valid_count >= 1 if combinator == "anyOf" else valid_count == 1
            if not valid:
                errors.append(f"{path} does not satisfy the registered {combinator} schema.")
    if "not" in schema and not _validate_value(path, value, schema["not"]):
        errors.append(f"{path} matches a prohibited schema.")
    return errors

def _matches_type(value: Any, expected: str) -> bool:
    if expected in ("any", None):
        return True
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    # Unknown schema types must fail closed. Silently accepting an unsupported
    # type would make the advertised contract stronger than the runtime check.
    return False
