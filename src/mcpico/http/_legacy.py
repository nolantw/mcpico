"""Streamable HTTP sessions for initialize-based clients (protocol revision 2025-11-25).

``initialize`` opens a session named by the ``Mcp-Session-Id`` response header. Later
POSTs carry it; requests are answered by the session (see :mod:`mcpico._legacy`),
and the client's answers to server requests arrive as POSTed responses. A GET opens
the session's notification stream and DELETE ends the session.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Protocol

from sse_starlette import EventSourceResponse
from starlette.requests import Request
from starlette.responses import Response

from .. import _jsonrpc as jsonrpc
from .._legacy import LegacySession
from ..auth import AccessToken
from ..errors import INVALID_REQUEST, MCPError

if TYPE_CHECKING:
    from .._server import Server

type Outgoing = jsonrpc.Request | jsonrpc.Notification
type Run = Callable[[Callable[[Outgoing], Awaitable[None]]], Awaitable[jsonrpc.Response]]

#: Seconds of inactivity after which a session is forgotten.
SESSION_IDLE_TIMEOUT = 3600.0
MAX_SESSIONS = 10_000


class Respond(Protocol):
    def __call__(
        self, request: Request, id: jsonrpc.RequestId, run: Run, *, stateless: bool = True
    ) -> Awaitable[Response]: ...


def _error(status: int, message: str, id: jsonrpc.RequestId | None = None) -> Response:
    body = jsonrpc.Response(id, error=MCPError(INVALID_REQUEST, message))
    return Response(jsonrpc.encode(body), status_code=status, media_type="application/json")


class LegacySessions:
    def __init__(self, server: Server, ping: float) -> None:
        self.server = server
        self.ping = ping
        self.sessions: dict[str, LegacySession] = {}

    def _find(self, request: Request, access: AccessToken | None) -> LegacySession | Response:
        session_id = request.headers.get("mcp-session-id")
        if session_id is None:
            return _error(400, "Bad Request: missing Mcp-Session-Id header")
        session = self.sessions.get(session_id)
        principal = access.principal if access else None
        if session is None or session.principal != principal:
            return _error(404, "Session not found")
        version = request.headers.get("mcp-protocol-version")
        if version is not None and version != session.version:
            return _error(400, f"Bad Request: unsupported MCP-Protocol-Version {version!r}")
        session.last_used = time.monotonic()
        return session

    def _open(self, message: jsonrpc.Request, access: AccessToken | None) -> Response:
        now = time.monotonic()
        for key, old in list(self.sessions.items()):
            if now - old.last_used > SESSION_IDLE_TIMEOUT:
                old.close()
                del self.sessions[key]
        if len(self.sessions) >= MAX_SESSIONS:
            return _error(503, "Too many sessions", message.id)
        try:
            session = LegacySession(self.server, message, access)
        except MCPError as exc:
            response = jsonrpc.Response(message.id, error=exc)
            return Response(jsonrpc.encode(response), media_type="application/json")
        self.sessions[session.id] = session
        result = jsonrpc.Response(message.id, result=session.initialize_result())
        return Response(
            jsonrpc.encode(result),
            media_type="application/json",
            headers={"Mcp-Session-Id": session.id},
        )

    async def post(
        self,
        request: Request,
        message: jsonrpc.Message,
        access: AccessToken | None,
        respond: Respond,
    ) -> Response:
        if (
            isinstance(message, jsonrpc.Request)
            and message.method == "initialize"
            and "mcp-session-id" not in request.headers
        ):
            return self._open(message, access)
        session = self._find(request, access)
        if isinstance(session, Response):
            return session
        match message:
            case jsonrpc.Response():
                session.receive(message)
                return Response(status_code=202)
            case jsonrpc.Notification():
                # Closing the response stream cancels a request; other notifications
                # (initialized, cancelled) need no action.
                return Response(status_code=202)
            case jsonrpc.Request():

                def run(send: Callable[[Outgoing], Awaitable[None]]) -> Awaitable[jsonrpc.Response]:
                    return session.handle(message, send, access_token=access)

                return await respond(request, message.id, run, stateless=False)

    def other(self, request: Request, access: AccessToken | None) -> Response:
        """GET opens the session's notification stream; DELETE ends the session."""
        session = self._find(request, access)
        if isinstance(session, Response):
            return session
        if request.method == "DELETE":
            del self.sessions[session.id]
            session.close()
            return Response(status_code=204)

        async def events() -> AsyncIterator[dict[str, str]]:
            async for notification in session.notifications():
                yield {"event": "message", "data": jsonrpc.encode(notification).decode()}

        return EventSourceResponse(events(), ping=self.ping, headers={"X-Accel-Buffering": "no"})
