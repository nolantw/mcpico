"""Turning typed Python functions into MCP tools, resources and prompts."""

from __future__ import annotations

import inspect
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, TypeAliasType

import msgspec

from ._context import Context
from .jsonrpc import JSONObject, as_list, as_object
from .types import (
    AudioContent,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    InputRequiredResult,
    ResourceLink,
    TextContent,
)

_CONTENT_CLASSES: tuple[type, ...] = (
    TextContent, ImageContent, AudioContent, ResourceLink, EmbeddedResource,
)  # fmt: skip
_UNSTRUCTURED: tuple[Any, ...] = (
    str,
    type(None),
    CallToolResult,
    InputRequiredResult,
    *_CONTENT_CLASSES,
)


@dataclass(frozen=True, slots=True)
class Signature:
    """The parameters of a handler function, minus its :class:`Context` parameter."""

    fn: Callable[..., Any]
    params: tuple[inspect.Parameter, ...]
    hints: dict[str, Any]
    context_param: str | None
    args_type: type[msgspec.Struct] | None

    async def call(self, arguments: dict[str, Any], ctx: Context) -> Any:
        if self.context_param is not None:
            arguments = {**arguments, self.context_param: ctx}
        result = self.fn(**arguments)
        if inspect.isawaitable(result):
            result = await result
        return result

    def convert(self, arguments: dict[str, Any], *, strict: bool = True) -> dict[str, Any]:
        """Validate and convert raw arguments using the parameter annotations.

        Raises :class:`msgspec.ValidationError`.
        """
        if self.args_type is None:
            return arguments
        value = msgspec.convert(arguments, self.args_type, strict=strict)
        return {p.name: getattr(value, p.name) for p in self.params}


def _is_context(annotation: Any) -> bool:
    return annotation is Context or (
        typing.get_origin(annotation) is typing.Annotated
        and typing.get_args(annotation)[0] is Context
    )


def inspect_function(fn: Callable[..., Any], *, name: str, typed: bool = True) -> Signature:
    """Inspect ``fn``. With ``typed``, build a struct validating its arguments."""
    sig = inspect.signature(fn)
    target = fn
    hints = typing.get_type_hints(
        target.func if isinstance(target, partial) else target, include_extras=True
    )
    context_param: str | None = None
    params: list[inspect.Parameter] = []
    for param in sig.parameters.values():
        annotation = hints.get(param.name, Any)
        if _is_context(annotation):
            if context_param is not None or param.kind not in (
                param.KEYWORD_ONLY,
                param.POSITIONAL_OR_KEYWORD,
            ):
                raise TypeError(f"{name}: declare one Context, as a keyword parameter")
            context_param = param.name
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
            if typed or (param.kind is param.POSITIONAL_ONLY and param.default is param.empty):
                raise TypeError(f"{name}: parameter {param.name!r} must be a keyword parameter")
            continue
        params.append(param)
    args_type = None
    if typed:
        fields = [
            (p.name, hints.get(p.name, Any))
            if p.default is p.empty
            else (p.name, hints.get(p.name, Any), p.default)
            for p in params
        ]
        args_type = msgspec.defstruct(f"{name}Arguments", fields, kw_only=True)
    return Signature(fn, tuple(params), hints, context_param, args_type)


def json_schema(tp: Any) -> JSONObject:
    """A self-contained JSON Schema for ``tp``, with any ``$defs`` at the root."""
    schema = msgspec.json.schema(tp)
    defs: JSONObject = schema.pop("$defs", {})
    ref = schema.get("$ref")
    # Inline the root definition unless the root type is recursive.
    if isinstance(ref, str) and len(schema) == 1 and ref not in _refs(defs):
        schema = dict(defs.pop(ref.rsplit("/", 1)[-1]))
        schema.pop("title", None)
    if defs:
        schema["$defs"] = defs
    return schema


def _refs(node: Any) -> list[str]:
    found: list[str] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if (obj := as_object(item)) is not None:
            ref = obj.get("$ref")
            if isinstance(ref, str):
                found.append(ref)
            stack.extend(obj.values())
        elif (items := as_list(item)) is not None:
            stack.extend(items)
    return found


def derive_input_schema(signature: Signature) -> JSONObject:
    assert signature.args_type is not None
    schema = json_schema(signature.args_type)
    schema.setdefault("properties", {})
    schema["type"] = "object"
    return schema


def _unalias(tp: Any) -> Any:
    while isinstance(tp, TypeAliasType):
        tp = tp.__value__
    return tp


def is_unstructured(tp: Any) -> bool:
    """Whether a return annotation describes content rather than structured data."""
    tp = _unalias(tp)
    if tp is inspect.Signature.empty or tp is Any or tp is object or tp in _UNSTRUCTURED:
        return True
    origin = typing.get_origin(tp)
    if origin is typing.Annotated:
        return is_unstructured(typing.get_args(tp)[0])
    if origin in (types.UnionType, typing.Union):
        return all(is_unstructured(arg) for arg in typing.get_args(tp))
    if origin is list:
        (item,) = typing.get_args(tp) or (Any,)
        item = _unalias(item)
        return item is not Any and is_unstructured(item)
    return False


def description_of(fn: Callable[..., Any]) -> str | None:
    doc = inspect.getdoc(fn)
    return doc or None
