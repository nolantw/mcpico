"""JSON-RPC 2.0 message framing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeGuard, cast

import msgspec

from .errors import INVALID_REQUEST, PARSE_ERROR, MCPError

type RequestId = str | int
type JSONObject = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Request:
    id: RequestId
    method: str
    params: JSONObject = field(default_factory=dict[str, Any])


@dataclass(frozen=True, slots=True)
class Notification:
    method: str
    params: JSONObject = field(default_factory=dict[str, Any])


@dataclass(frozen=True, slots=True)
class Response:
    """A result (``error is None``) or an error response."""

    id: RequestId | None
    result: JSONObject | None = None
    error: MCPError | None = None


type Message = Request | Notification | Response

_encoder = msgspec.json.Encoder()


def as_object(value: object) -> JSONObject | None:
    """Narrow an untyped JSON value to an object, or ``None`` if it is not one."""
    return cast(JSONObject, value) if isinstance(value, dict) else None


def is_request_id(value: object) -> TypeGuard[RequestId]:
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def encode(message: Message) -> bytes:
    """Encode a message as compact single-line JSON."""
    out: JSONObject = {"jsonrpc": "2.0"}
    match message:
        case Request(id=id, method=method, params=params):
            out |= {"id": id, "method": method, "params": params}
        case Notification(method=method, params=params):
            out["method"] = method
            if params:
                out["params"] = params
        case Response(id=id, result=result, error=error):
            if id is not None:
                out["id"] = id
            if error is not None:
                out["error"] = error.to_dict()
            else:
                out["result"] = result if result is not None else {}
    return _encoder.encode(out)


def decode(data: bytes | str) -> Message:
    """Decode one JSON-RPC message.

    Raises :class:`MCPError` with ``PARSE_ERROR`` or ``INVALID_REQUEST``.
    """
    try:
        obj = msgspec.json.decode(data)
    except msgspec.DecodeError as exc:
        raise MCPError(PARSE_ERROR, f"Parse error: {exc}") from None
    return from_object(obj)


def from_object(obj: Any) -> Message:
    if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":  # pyright: ignore[reportUnknownMemberType]
        raise MCPError(INVALID_REQUEST, "Invalid Request: not a JSON-RPC 2.0 object")
    msg: JSONObject = obj  # pyright: ignore[reportUnknownVariableType]
    params = msg.get("params", {})
    if not isinstance(params, dict):
        raise MCPError(INVALID_REQUEST, "Invalid Request: 'params' must be an object")
    if "method" in msg:
        method = msg["method"]
        if not isinstance(method, str):
            raise MCPError(INVALID_REQUEST, "Invalid Request: 'method' must be a string")
        if "id" not in msg:
            return Notification(method, params)  # pyright: ignore[reportUnknownArgumentType]
        if not is_request_id(msg["id"]):
            raise MCPError(INVALID_REQUEST, "Invalid Request: 'id' must be a string or integer")
        return Request(msg["id"], method, params)  # pyright: ignore[reportUnknownArgumentType]
    id = msg.get("id")
    if id is not None and not is_request_id(id):
        raise MCPError(INVALID_REQUEST, "Invalid Response: bad 'id'")
    if "error" in msg:
        error = msg["error"]
        if not isinstance(error, dict):
            raise MCPError(INVALID_REQUEST, "Invalid Response: 'error' must be an object")
        return Response(id, error=MCPError.from_dict(error))  # pyright: ignore[reportUnknownArgumentType]
    result = msg.get("result")
    if id is None or not isinstance(result, dict):
        raise MCPError(INVALID_REQUEST, "Invalid Response: needs 'id' and an object 'result'")
    return Response(id, result=result)  # pyright: ignore[reportUnknownArgumentType]
