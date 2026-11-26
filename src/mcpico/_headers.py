"""Mirroring of request fields into Streamable HTTP headers (``Mcp-Name``, ``Mcp-Param-*``)."""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from typing import Any, Literal, cast

from ._jsonrpc import as_object

type JSONObject = dict[str, Any]
type HeaderType = Literal["string", "integer", "boolean"]

_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_SAFE_VALUE = re.compile(r"^[\x20-\x7e\t]*$")
_PREFIX, _SUFFIX = "=?base64?", "?="
MAX_SAFE_INTEGER = 2**53 - 1

# Keywords whose values are subschemas that are *not* statically reachable via `properties`.
_SCHEMA_KEYWORDS = frozenset(
    {
        "items", "contains", "additionalProperties", "propertyNames", "not", "if", "then",
        "else", "unevaluatedItems", "unevaluatedProperties", "contentSchema", "additionalItems",
    }
)  # fmt: skip
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAP_KEYWORDS = frozenset({"patternProperties", "$defs", "definitions", "dependentSchemas"})


@dataclass(frozen=True, slots=True)
class HeaderParam:
    """A tool argument mirrored into an ``Mcp-Param-{name}`` header."""

    name: str
    path: tuple[str, ...]
    type: HeaderType

    @property
    def header(self) -> str:
        return f"Mcp-Param-{self.name}"

    def lookup(self, arguments: JSONObject | None) -> Any:
        value: Any = arguments
        for key in self.path:
            obj = as_object(value)
            if obj is None:
                return None
            value = obj.get(key)
        return value


def header_params(input_schema: JSONObject) -> list[HeaderParam]:
    """Collect and validate the ``x-mcp-header`` annotations of a tool's input schema.

    Raises :class:`ValueError` when an annotation violates the specification's constraints.
    """
    found: list[HeaderParam] = []

    def walk(schema: Any, path: tuple[str, ...] | None) -> None:
        node = as_object(schema)
        if node is None:
            return
        if "x-mcp-header" in node:
            name = node["x-mcp-header"]
            if path is None or not path:
                raise ValueError("x-mcp-header must be on a property reachable via 'properties'")
            if not isinstance(name, str) or not _TOKEN.match(name):
                raise ValueError(f"x-mcp-header {name!r} is not a valid HTTP field-name token")
            kind = node.get("type")
            if kind not in ("string", "integer", "boolean"):
                raise ValueError(
                    f"x-mcp-header {name!r} must annotate a string, integer or boolean"
                )
            found.append(HeaderParam(name, path, kind))
        for key, value in node.items():
            if key == "properties" and (props := as_object(value)) is not None:
                for prop, sub in props.items():
                    walk(sub, None if path is None else (*path, prop))
            elif key in _SCHEMA_KEYWORDS:
                walk(value, None)
            elif key in _SCHEMA_LIST_KEYWORDS and isinstance(value, list):
                items = cast(list[object], value)
                for sub in items:
                    walk(sub, None)
            elif key in _SCHEMA_MAP_KEYWORDS and (defs := as_object(value)) is not None:
                for sub in defs.values():
                    walk(sub, None)

    walk(input_schema, ())
    names = [p.name.lower() for p in found]
    if len(names) != len(set(names)):
        raise ValueError("x-mcp-header values must be case-insensitively unique")
    return found


def encode_value(value: str | int | bool) -> str:
    """Encode a value for an ``Mcp-Name`` or ``Mcp-Param-*`` header."""
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        if abs(value) > MAX_SAFE_INTEGER:
            raise ValueError(f"integer {value} is outside the safe header range")
        text = str(value)
    else:
        text = value
    sentinel = text.startswith(_PREFIX) and text.endswith(_SUFFIX)
    if sentinel or text != text.strip() or not _SAFE_VALUE.match(text):
        return _PREFIX + base64.b64encode(text.encode()).decode("ascii") + _SUFFIX
    return text


def decode_value(header: str) -> str:
    """Decode a header value, raising :class:`ValueError` if it is malformed."""
    if header.startswith(_PREFIX) and header.endswith(_SUFFIX) and len(header) >= 11:
        try:
            raw = base64.b64decode(header[len(_PREFIX) : -len(_SUFFIX)], validate=True)
            return raw.decode()
        except (binascii.Error, UnicodeDecodeError):
            raise ValueError("malformed Base64 header value") from None
    if not _SAFE_VALUE.match(header):
        raise ValueError("header value contains invalid characters")
    return header


def matches(param: HeaderParam, header: str, value: Any) -> bool:
    """Whether a decoded header value equals the corresponding body value."""
    match param.type:
        case "boolean":
            return isinstance(value, bool) and header == ("true" if value else "false")
        case "integer":
            if isinstance(value, bool) or not isinstance(value, int | float):
                return False
            try:
                return float(header) == value
            except ValueError:
                return False
        case "string":
            return isinstance(value, str) and header == value
