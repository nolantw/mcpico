"""Streamable HTTP server binding as a Starlette (ASGI) application."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import msgspec
from sse_starlette import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .. import _jsonrpc as jsonrpc
from .._headers import decode_value, matches
from .._legacy import is_legacy, legacy_versions
from ..auth import AccessToken, InsufficientScopeError, ProtectedResource
from ..errors import (
    HEADER_MISMATCH,
    INTERNAL_ERROR,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    MCPError,
)
from ._legacy import LegacySessions

if TYPE_CHECKING:
    from .._server import Server

type Outgoing = jsonrpc.Request | jsonrpc.Notification
type Run = Callable[[Callable[[Outgoing], Awaitable[None]]], Awaitable[jsonrpc.Response]]

__all__ = ["create_app", "serve", "serve_async"]

logger = logging.getLogger("mcpico.http")

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]", "::1"})
_NAME_PARAM = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
_META_VERSION = "io.modelcontextprotocol/protocolVersion"


def _error(status: int, error: MCPError, id: jsonrpc.RequestId | None = None) -> Response:
    return Response(
        jsonrpc.encode(jsonrpc.Response(id, error=error)),
        status_code=status,
        media_type="application/json",
    )


def _status(error: MCPError) -> int:
    return 404 if error.code == METHOD_NOT_FOUND else 400


@dataclass(frozen=True, slots=True)
class _Failure:
    exc: BaseException


class _Endpoint:
    def __init__(
        self,
        server: Server,
        allowed_origins: frozenset[str],
        auth: ProtectedResource | None,
        metadata_url: str | None,
        ping: float,
    ) -> None:
        self.server = server
        self.allowed_origins = allowed_origins
        self.auth = auth
        self.metadata_url = metadata_url
        self.ping = ping
        self.legacy: LegacySessions | None = None
        if legacy_versions(server):
            self.legacy = LegacySessions(server, ping)

    def _origin_allowed(self, origin: str) -> bool:
        if origin in self.allowed_origins:
            return True
        host = urlsplit(origin).hostname
        return host is not None and (host in _LOCAL_HOSTS or f"[{host}]" in _LOCAL_HOSTS)

    def _challenge(
        self, status: int, error: str | None, scopes: Iterable[str], description: str
    ) -> Response:
        parts = (
            [f'resource_metadata="{self.metadata_url}"'] if self.metadata_url is not None else []
        )
        if error is not None:
            parts.append(f'error="{error}"')
        if scope := " ".join(scopes):
            parts.append(f'scope="{scope}"')
        if error is not None:
            parts.append(f'error_description="{description}"')
        return Response(
            description,
            status_code=status,
            headers={"WWW-Authenticate": "Bearer " + ", ".join(parts)},
        )

    async def _authenticate(self, request: Request) -> AccessToken | Response | None:
        if self.auth is None:
            return None
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        required = self.auth.required_scopes
        if scheme.lower() != "bearer" or not token:
            return self._challenge(401, None, required, "Authorization required")
        access = await self.auth.verifier.verify(token.strip())
        if access is None:
            return self._challenge(401, "invalid_token", required, "The access token is invalid")
        if missing := [s for s in required if s not in access.scopes]:
            return self._challenge(403, "insufficient_scope", missing, "Insufficient scope")
        return access

    def _check_headers(self, request: Request, message: jsonrpc.Request) -> MCPError | None:
        headers = request.headers
        meta = jsonrpc.as_object(message.params.get("_meta")) or {}
        version = headers.get("mcp-protocol-version")
        if version is None:
            return MCPError(HEADER_MISMATCH, "Header mismatch: missing MCP-Protocol-Version header")
        if version != meta.get(_META_VERSION, version):
            return MCPError(
                HEADER_MISMATCH, "Header mismatch: MCP-Protocol-Version does not match body"
            )
        if headers.get("mcp-method") != message.method:
            return MCPError(
                HEADER_MISMATCH, "Header mismatch: Mcp-Method missing or does not match body"
            )
        field = _NAME_PARAM.get(message.method)
        if field is not None:
            name = headers.get("mcp-name")
            try:
                decoded = None if name is None else decode_value(name)
            except ValueError as exc:
                return MCPError(HEADER_MISMATCH, f"Header mismatch: Mcp-Name: {exc}")
            if decoded is None or decoded != message.params.get(field):
                return MCPError(
                    HEADER_MISMATCH, "Header mismatch: Mcp-Name missing or does not match body"
                )
        if message.method == "tools/call":
            tool = message.params.get("name")
            arguments = jsonrpc.as_object(message.params.get("arguments"))
            for param in self.server.header_params(tool) if isinstance(tool, str) else ():
                value = param.lookup(arguments)
                raw = headers.get(param.header)
                if value is None and raw is None:
                    continue
                try:
                    decoded = None if raw is None else decode_value(raw)
                except ValueError as exc:
                    return MCPError(HEADER_MISMATCH, f"Header mismatch: {param.header}: {exc}")
                if decoded is None or not matches(param, decoded, value):
                    return MCPError(
                        HEADER_MISMATCH,
                        f"Header mismatch: {param.header} missing or does not match body",
                    )
        return None

    async def handle(self, request: Request) -> Response:
        session = "mcp-session-id" in request.headers and self.legacy is not None
        if request.method != "POST" and not session:
            return Response(status_code=405, headers={"Allow": "POST"})
        origin = request.headers.get("origin")
        if origin is not None and not self._origin_allowed(origin):
            return _error(403, MCPError(INVALID_REQUEST, "Forbidden: origin not allowed"))
        access = await self._authenticate(request)
        if isinstance(access, Response):
            return access
        if self.legacy is not None and request.method != "POST":
            return self.legacy.other(request, access)
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            return _error(415, MCPError(INVALID_REQUEST, "Content-Type must be application/json"))
        try:
            message = jsonrpc.decode(await request.body())
        except MCPError as exc:
            return _error(400, exc)
        initialize = isinstance(message, jsonrpc.Request) and message.method == "initialize"
        modern = isinstance(message, jsonrpc.Request) and not is_legacy(message)
        if self.legacy is not None and (session or initialize) and not modern:
            return await self.legacy.post(request, message, access, self._respond)
        if isinstance(message, jsonrpc.Notification):
            return Response(status_code=202)  # cancellation on HTTP is closing the stream
        if isinstance(message, jsonrpc.Response):
            return _error(400, MCPError(INVALID_REQUEST, "Clients must not send responses"))
        # An initialize-based client sends no headers to check; tell it the versions.
        error = self.server.validate(message) if initialize and not modern else None
        error = error or self._check_headers(request, message) or self.server.validate(message)
        if error is not None:
            return _error(_status(error), error, message.id)

        def run(send: Callable[[Outgoing], Awaitable[None]]) -> Awaitable[jsonrpc.Response]:
            async def notify(method: str, params: dict[str, Any]) -> None:
                await send(jsonrpc.Notification(method, params))

            return self.server.dispatch(message, notify, access_token=access)

        return await self._respond(request, message.id, run)

    async def _respond(
        self, request: Request, id: jsonrpc.RequestId, run: Run, *, stateless: bool = True
    ) -> Response:
        """Answer one request with JSON, or with an SSE stream once it sends messages."""
        queue: asyncio.Queue[jsonrpc.Message | _Failure] = asyncio.Queue()

        async def send(message: Outgoing) -> None:
            queue.put_nowait(message)

        async def process() -> None:
            try:
                queue.put_nowait(await run(send))
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # reported to the response below
                queue.put_nowait(_Failure(exc))

        task = asyncio.create_task(process())
        disconnected = asyncio.create_task(_wait_disconnect(request))
        getter = asyncio.ensure_future(queue.get())
        await asyncio.wait({getter, disconnected}, return_when=asyncio.FIRST_COMPLETED)
        disconnected.cancel()
        if not getter.done():  # the client went away: that cancels the request
            getter.cancel()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return Response(status_code=499)
        first = getter.result()
        if isinstance(first, _Failure):
            return self._failure(first.exc, id)
        if isinstance(first, jsonrpc.Response):
            # Nothing was streamed before completion, so a plain JSON body suffices.
            missing = (
                stateless
                and first.error is not None
                and first.error.code == MISSING_REQUIRED_CLIENT_CAPABILITY
            )
            return Response(
                jsonrpc.encode(first),
                status_code=400 if missing else 200,
                media_type="application/json",
            )

        async def events() -> AsyncIterator[dict[str, str]]:
            item: jsonrpc.Message | _Failure = first
            try:
                while True:
                    if isinstance(item, _Failure):
                        error = MCPError(INTERNAL_ERROR, "Internal error")
                        item = jsonrpc.Response(id, error=error)
                    yield {"event": "message", "data": jsonrpc.encode(item).decode()}
                    if isinstance(item, jsonrpc.Response):
                        return
                    item = await queue.get()
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

        return EventSourceResponse(events(), ping=self.ping, headers={"X-Accel-Buffering": "no"})

    def _failure(self, exc: BaseException, id: jsonrpc.RequestId) -> Response:
        if isinstance(exc, InsufficientScopeError):
            description = exc.description or "Insufficient scope"
            return self._challenge(403, "insufficient_scope", exc.scopes, description)
        logger.error("unhandled error", exc_info=exc)
        return _error(500, MCPError(INTERNAL_ERROR, "Internal error"), id)


async def _wait_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


def create_app(
    server: Server,
    *,
    path: str = "/mcp",
    allowed_origins: Iterable[str] = (),
    auth: ProtectedResource | None = None,
    ping: float = 15.0,
) -> Starlette:
    """Create an ASGI application serving ``server`` over Streamable HTTP.

    Args:
        server: The MCP server.
        path: Path of the MCP endpoint.
        allowed_origins: Browser origins allowed to call the endpoint, besides local
            ones (``localhost``, ``127.0.0.1``, ``[::1]``). Requests without an
            ``Origin`` header are always allowed.
        auth: Protect the endpoint with OAuth 2.1 bearer tokens.
        ping: Seconds between SSE keep-alive comments on streamed responses.
    """
    metadata_url: str | None = None
    routes: list[Route] = []
    if auth is not None:
        resource = urlsplit(auth.resource)
        well_known = "/.well-known/oauth-protected-resource" + resource.path.rstrip("/")
        metadata_url = f"{resource.scheme}://{resource.netloc}{well_known}"
        document = msgspec.to_builtins(auth.metadata())

        async def metadata(_: Request) -> Response:
            return JSONResponse(document, headers={"Cache-Control": "public, max-age=3600"})

        routes.append(Route(well_known, metadata, methods=["GET"]))
    endpoint = _Endpoint(server, frozenset(allowed_origins), auth, metadata_url, ping)
    routes.append(Route(path, endpoint.handle, methods=["POST", "GET", "DELETE"]))

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        yield
        server.close()

    return Starlette(routes=routes, lifespan=lifespan)


async def serve_async(
    server: Server,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/mcp",
    allowed_origins: Iterable[str] = (),
    auth: ProtectedResource | None = None,
    ssl_cert: str | os.PathLike[str] | None = None,
    ssl_key: str | os.PathLike[str] | None = None,
    ready: asyncio.Event | None = None,
) -> None:
    """Serve ``server`` over Streamable HTTP in this process until cancelled.

    Runs on Granian. Cancelling the task shuts down gracefully: open
    ``subscriptions/listen`` streams are ended and in-flight requests are drained.

    Args:
        host: Interface to bind. Keep the default ``127.0.0.1`` for local servers.
        port: TCP port to listen on.
        ssl_cert: TLS certificate file, to serve HTTPS directly.
        ssl_key: TLS private key file.
        ready: Set once the server accepts connections.

    The remaining arguments are as for :func:`create_app`.
    """
    from ._granian import run_asgi

    app = create_app(server, path=path, allowed_origins=allowed_origins, auth=auth)
    await run_asgi(
        app,
        host=host,
        port=port,
        ssl_cert=Path(ssl_cert) if ssl_cert is not None else None,
        ssl_key=Path(ssl_key) if ssl_key is not None else None,
        ready=ready,
        before_stop=server.close,
    )


def serve(server: Server, **options: Any) -> None:
    """Serve ``server`` over Streamable HTTP until interrupted (Ctrl+C).

    Takes the same keyword arguments as :func:`serve_async`.
    """
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(serve_async(server, **options))
