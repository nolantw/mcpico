"""Errors raised and reported by MCPico."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, override

if TYPE_CHECKING:
    from .types import CallToolResult

__all__ = [
    "HEADER_MISMATCH",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "MISSING_REQUIRED_CLIENT_CAPABILITY",
    "PARSE_ERROR",
    "UNSUPPORTED_PROTOCOL_VERSION",
    "ConnectionClosedError",
    "MCPError",
    "MissingCapabilityError",
    "ProtocolViolationError",
    "RequestTimeoutError",
    "ToolError",
    "UnsupportedVersionError",
]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021
UNSUPPORTED_PROTOCOL_VERSION = -32022


class MCPError(Exception):
    """A JSON-RPC error, either received from the peer or raised by a handler.

    Raise it from a server handler to return a specific JSON-RPC error to the client.
    """

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}(code={self.code}, message={self.message!r})"

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error

    @staticmethod
    def from_dict(error: dict[str, Any]) -> MCPError:
        code = error.get("code")
        message = error.get("message")
        if not isinstance(code, int) or not isinstance(message, str):
            return ProtocolViolationError(f"malformed JSON-RPC error object: {error!r}")
        data = error.get("data")
        if code == UNSUPPORTED_PROTOCOL_VERSION and isinstance(data, dict):
            return UnsupportedVersionError(message, cast(dict[str, Any], data))
        if code == MISSING_REQUIRED_CLIENT_CAPABILITY:
            return MissingCapabilityError(message, data)
        return MCPError(code, message, data)


class UnsupportedVersionError(MCPError):
    """The server does not support the requested protocol version."""

    def __init__(self, message: str, data: dict[str, Any]) -> None:
        super().__init__(UNSUPPORTED_PROTOCOL_VERSION, message, data)
        supported: object = data.get("supported")
        versions = cast(list[object], supported) if isinstance(supported, list) else []
        self.supported: list[str] = [v for v in versions if isinstance(v, str)]
        requested: object = data.get("requested")
        self.requested: str | None = requested if isinstance(requested, str) else None


class MissingCapabilityError(MCPError):
    """The request needs a client capability the client did not declare."""

    def __init__(self, message: str, data: Any) -> None:
        super().__init__(MISSING_REQUIRED_CLIENT_CAPABILITY, message, data)


class ProtocolViolationError(MCPError):
    """The peer sent a message that does not conform to the protocol."""

    def __init__(self, message: str) -> None:
        super().__init__(INVALID_REQUEST, message)


class RequestTimeoutError(TimeoutError):
    """A request did not complete within its timeout. Raised locally, never sent."""


class ConnectionClosedError(ConnectionError):
    """The transport closed before a response was received."""


class ToolError(Exception):
    """A tool call failed. Raised locally by :meth:`CallToolResult.parse`, never sent."""

    def __init__(self, result: CallToolResult) -> None:
        super().__init__(result.text or "the tool call failed")
        self.result = result
