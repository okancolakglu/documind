"""JSON-schema preparation for vendor structured-output APIs (ADR-0007).

Pydantic emits ``$defs``/``$ref``, titles and validation keywords. Each vendor accepts a
different subset, so the adapters send a simplified schema and the full Pydantic model validates
the answer again afterwards. Dropping a keyword here never weakens validation: it only stops the
vendor from rejecting the request.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

_REF_PREFIX = "#/$defs/"
# Keywords no vendor needs to constrain decoding; Pydantic re-checks them.
_COMMON_DROP = frozenset({"title", "default", "examples", "$schema"})
_VALIDATION_ONLY = frozenset(
    {
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)


def inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Replace every local ``$ref`` with the definition it points to and drop ``$defs``.

    Recursive schemas are not supported by any vendor, so a cycle raises ``ValueError``.
    """
    defs: dict[str, Any] = schema.get("$defs", {})

    def resolve(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith(_REF_PREFIX):
                name = ref.removeprefix(_REF_PREFIX)
                if name in seen:
                    msg = f"recursive schema reference {ref!r} is not supported"
                    raise ValueError(msg)
                merged = {**defs[name], **{k: v for k, v in node.items() if k != "$ref"}}
                return resolve(merged, (*seen, name))
            return {k: resolve(v, seen) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item, seen) for item in node]
        return node

    result: dict[str, Any] = resolve(copy.deepcopy(schema), ())
    return result


def drop_keys(schema: Any, keys: Iterable[str]) -> Any:
    """Remove ``keys`` everywhere, except inside ``properties`` maps where they are field names."""
    drop = frozenset(keys)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for key, value in node.items():
                if key == "properties" and isinstance(value, dict):
                    out[key] = {name: walk(sub) for name, sub in value.items()}
                elif key not in drop:
                    out[key] = walk(value)
            return out
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


def _objects(node: Any) -> Iterable[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for sub in value.values():
                    yield from _objects(sub)
            else:
                yield from _objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _objects(item)


def closed_objects(schema: dict[str, Any], *, require_all: bool) -> dict[str, Any]:
    """Set ``additionalProperties: false`` on every object (OpenAI strict mode and Anthropic
    require it); with ``require_all`` every property is also listed in ``required`` (OpenAI)."""
    for obj in _objects(schema):
        obj["additionalProperties"] = False
        if require_all:
            obj["required"] = list(obj.get("properties", {}))
    return schema


def const_to_enum(schema: Any) -> Any:
    """``{"const": x}`` -> ``{"enum": [x]}`` for vendors without ``const`` (Gemini)."""
    if isinstance(schema, dict):
        out = {k: const_to_enum(v) for k, v in schema.items() if k != "const"}
        if "const" in schema:
            out["enum"] = [schema["const"]]
        return out
    if isinstance(schema, list):
        return [const_to_enum(item) for item in schema]
    return schema


def openai_schema(schema: dict[str, Any]) -> dict[str, Any]:
    prepared = drop_keys(inline_refs(schema), _COMMON_DROP | _VALIDATION_ONLY)
    return closed_objects(prepared, require_all=True)


def anthropic_schema(schema: dict[str, Any]) -> dict[str, Any]:
    prepared = drop_keys(inline_refs(schema), _COMMON_DROP | _VALIDATION_ONLY)
    return closed_objects(prepared, require_all=False)


def gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Gemini's ``responseSchema`` is an OpenAPI 3 subset: no ``additionalProperties``, no
    ``const``. Array and string bounds are dropped as everywhere else."""
    prepared = drop_keys(
        inline_refs(schema), _COMMON_DROP | _VALIDATION_ONLY | {"additionalProperties"}
    )
    result: dict[str, Any] = const_to_enum(prepared)
    return result


def ollama_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Ollama compiles the JSON schema into a grammar; plain, inlined schemas work best."""
    result: dict[str, Any] = drop_keys(inline_refs(schema), _COMMON_DROP)
    return result
