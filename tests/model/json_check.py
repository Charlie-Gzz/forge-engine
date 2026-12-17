"""A small JSON-schema checker for the features the structured-output suite uses, written independently of xgrammar.

Supports: type (one or a list), properties, required, additionalProperties: false, enum, items, minItems,
maxItems, minimum, maximum, pattern. Anything else in a schema raises, so the suite can't silently use
a feature this checker ignores. Returns a list of problems (empty = valid).
"""

from __future__ import annotations

import json
import re

KNOWN = {"type", "properties", "required", "additionalProperties", "enum", "items", "minItems", "maxItems",
         "minimum", "maximum", "pattern"}  # fmt: skip
TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def check(value, schema: dict, path: str = "$") -> list[str]:
    unknown = set(schema) - KNOWN
    if unknown:
        raise ValueError(f"{path}: the checker does not support {sorted(unknown)}")
    problems: list[str] = []
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(TYPES[t](value) for t in types):
            return [f"{path}: expected {types}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        problems += [f"{path}: missing {k!r}" for k in schema.get("required", []) if k not in value]
        if schema.get("additionalProperties") is False:
            problems += [f"{path}: unexpected {k!r}" for k in value if k not in props]
        for k, v in value.items():
            if k in props:
                problems += check(v, props[k], f"{path}.{k}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{path}: {len(value)} items < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{path}: {len(value)} items > maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, v in enumerate(value):
                problems += check(v, schema["items"], f"{path}[{i}]")
    if TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, str) and "pattern" in schema and re.search(schema["pattern"], value) is None:
        problems.append(f"{path}: {value!r} does not match {schema['pattern']!r}")
    return problems


def check_text(text: str, schema: dict | None) -> list[str]:
    """Parse then check; schema None means "any JSON object" (json_object mode)."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        return [f"not JSON: {e}"]
    if schema is None:
        return [] if isinstance(value, dict) else [f"expected an object, got {type(value).__name__}"]
    return check(value, schema)
