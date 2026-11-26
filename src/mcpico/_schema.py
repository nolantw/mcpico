"""JSON Schema compilation and validation (JSON Schema 2020-12 by default)."""

from __future__ import annotations

from typing import Any

import jsonschema_rs

type JSONObject = dict[str, Any]

# Bounds that keep a hostile schema from becoming a denial-of-service vector.
MAX_SCHEMA_DEPTH = 64
MAX_SCHEMA_NODES = 10_000


class SchemaError(ValueError):
    """A JSON Schema is invalid, too complex, or uses an unsupported dialect."""


def _check_bounds(schema: object) -> None:
    nodes = 0
    stack: list[tuple[object, int]] = [(schema, 1)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if depth > MAX_SCHEMA_DEPTH:
            raise SchemaError(f"schema nesting exceeds {MAX_SCHEMA_DEPTH} levels")
        if nodes > MAX_SCHEMA_NODES:
            raise SchemaError(f"schema has more than {MAX_SCHEMA_NODES} nodes")
        if isinstance(node, dict):
            stack.extend((v, depth + 1) for v in node.values())  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        elif isinstance(node, list):
            stack.extend((v, depth + 1) for v in node)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


class Validator:
    """A compiled JSON Schema. Network ``$ref``s are never dereferenced."""

    __slots__ = ("_validator", "schema")

    def __init__(self, schema: JSONObject | bool) -> None:
        if not isinstance(schema, (bool, dict)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise SchemaError("a JSON Schema must be an object or a boolean")
        _check_bounds(schema)
        try:
            self._validator = jsonschema_rs.validator_for(schema, offline=True)
        except (jsonschema_rs.ValidationError, jsonschema_rs.ReferencingError, ValueError) as exc:
            raise SchemaError(f"invalid JSON Schema: {exc}") from None
        self.schema = schema

    def errors(self, instance: Any) -> list[str]:
        """Return human-readable validation errors (empty when valid)."""
        try:
            return [
                f"/{'/'.join(map(str, e.instance_path))}: {e.message}"
                for e in self._validator.iter_errors(instance)
            ]
        except jsonschema_rs.ReferencingError as exc:
            return [f"unresolvable reference: {exc}"]

    def is_valid(self, instance: Any) -> bool:
        return not self.errors(instance)
