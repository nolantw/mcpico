"""The client transport interface and an in-process transport."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from . import jsonrpc

if TYPE_CHECKING:
    from ._server import Server
    from .auth import AccessToken

__all__ = ["MemoryTransport", "SessionTransport", "Transport"]

type Incoming = jsonrpc.Notification | jsonrpc.Response
type RequestHandler = Callable[[jsonrpc.Request], Awaitable[jsonrpc.Response]]


class Transport(Protocol):
    """Carries requests from a :class:`~mcpico.Client` to a server.

    :meth:`send` delivers one request and yields the notifications related to it,
    ending with its response. Leaving the context before the response arrives
    cancels the request.
    """

    #: Whether request fields are mirrored into HTTP headers (Streamable HTTP).
    uses_http_headers: bool

    async def start(self) -> None:
        """Connect. Called once, before any request."""
        ...

    async def close(self) -> None:
        """Disconnect and release resources."""
        ...

    def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AbstractAsyncContextManager[AsyncIterator[Incoming]]:
        """Send one request, with HTTP ``headers`` if the transport uses them."""
        ...


@runtime_checkable
class SessionTransport(Transport, Protocol):
    """A transport that can also carry an initialize-based (2025-11-25) session.

    Such servers send requests of their own (elicitation, ping) and expect
    notifications and responses outside any request. The client sets
    :attr:`request_handler` after ``initialize``; the transport calls it for each
    server request and delivers the answer with :meth:`post`.
    """

    request_handler: RequestHandler | None

    async def post(
        self,
        message: jsonrpc.Notification | jsonrpc.Response,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Send a message that answers or follows no request of the client."""
        ...


class MemoryTransport:
    """Connects a client directly to a :class:`~mcpico.Server` in the same process.

    Useful for testing servers without a subprocess or network.
    """

    uses_http_headers = False

    def __init__(self, server: Server, *, access_token: AccessToken | None = None) -> None:
        self.server = server
        self.access_token = access_token

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    @asynccontextmanager
    async def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AsyncGenerator[AsyncIterator[Incoming]]:
        queue: asyncio.Queue[Incoming] = asyncio.Queue()

        async def notify(method: str, params: dict[str, Any]) -> None:
            queue.put_nowait(jsonrpc.Notification(method, params))

        async def run() -> None:
            # Round-trip through JSON so both sides see exactly what a wire would carry.
            wire = jsonrpc.decode(jsonrpc.encode(request))
            assert isinstance(wire, jsonrpc.Request)
            response = await self.server.handle(wire, notify, access_token=self.access_token)
            decoded = jsonrpc.decode(jsonrpc.encode(response))
            assert isinstance(decoded, jsonrpc.Response)
            queue.put_nowait(decoded)

        task = asyncio.create_task(run())

        async def stream() -> AsyncGenerator[Incoming]:
            while True:
                getter = asyncio.create_task(queue.get())
                try:
                    await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError:
                    getter.cancel()
                    raise
                if not getter.done():
                    getter.cancel()
                    task.result()  # re-raise the server-side failure
                    continue
                message = getter.result()
                yield message
                if isinstance(message, jsonrpc.Response):
                    return

        try:
            async with aclosing(stream()) as messages:
                yield messages
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
