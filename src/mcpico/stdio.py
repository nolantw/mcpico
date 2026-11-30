"""The stdio transport: newline-delimited JSON-RPC over a subprocess's standard streams."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager
from typing import IO, TYPE_CHECKING, Any

from . import jsonrpc
from ._legacy import LegacySession, is_legacy, legacy_versions
from ._transport import Incoming, RequestHandler
from .errors import ConnectionClosedError, MCPError

if TYPE_CHECKING:
    from ._server import Server

__all__ = ["StdioTransport", "serve_stdio"]

logger = logging.getLogger("mcpico.stdio")

MAX_LINE = 32 * 1024 * 1024
_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"


async def serve_stdio(
    server: Server, *, stdin: IO[bytes] | None = None, stdout: IO[bytes] | None = None
) -> None:
    """Serve ``server`` over stdin/stdout until stdin is closed."""
    reader = stdin or sys.stdin.buffer
    writer = stdout or sys.stdout.buffer
    tasks: dict[jsonrpc.RequestId, asyncio.Task[None]] = {}
    # An initialize request makes this connection a 2025-11-25 session.
    session: LegacySession | None = None
    pump: asyncio.Task[None] | None = None

    def write(message: jsonrpc.Message) -> None:
        # A synchronous write is atomic with respect to other tasks on the loop.
        writer.write(jsonrpc.encode(message) + b"\n")
        writer.flush()

    async def send_message(message: jsonrpc.Request | jsonrpc.Notification) -> None:
        write(message)

    async def forward(session: LegacySession) -> None:
        async for notification in session.notifications():
            write(notification)

    async def handle(request: jsonrpc.Request) -> jsonrpc.Response:
        nonlocal session

        async def send(method: str, params: dict[str, Any]) -> None:
            write(jsonrpc.Notification(method, params))

        if not is_legacy(request):
            return await server.handle(request, send)
        if session is not None:
            return await session.handle(request, send_message)
        if request.method == "initialize" and legacy_versions(server):
            session = LegacySession(server, request, None)
            return jsonrpc.Response(request.id, result=session.initialize_result())
        return await server.handle(request, send)

    async def process(request: jsonrpc.Request) -> None:
        try:
            response = await handle(request)
        except MCPError as exc:
            response = jsonrpc.Response(request.id, error=exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("error handling %s", request.method)
            response = jsonrpc.Response(request.id, error=MCPError(-32603, "Internal error"))
        finally:
            tasks.pop(request.id, None)
        write(response)

    try:
        while line := await asyncio.to_thread(reader.readline):
            if not line.strip():
                continue
            try:
                message = jsonrpc.decode(line)
            except MCPError as exc:
                write(jsonrpc.Response(None, error=exc))
                continue
            match message:
                case jsonrpc.Request(id=id) if id in tasks:
                    write(jsonrpc.Response(id, error=MCPError(-32600, "Duplicate request id")))
                case jsonrpc.Request(id=id):
                    tasks[id] = asyncio.create_task(process(message))
                case jsonrpc.Response() if session is not None:
                    session.receive(message)
                case jsonrpc.Notification(method="notifications/initialized") if (
                    session is not None and pump is None
                ):
                    pump = asyncio.create_task(forward(session))
                case jsonrpc.Notification(method="notifications/cancelled", params=params):
                    target = params.get("requestId")
                    task = tasks.pop(target, None) if jsonrpc.is_request_id(target) else None
                    if task is not None:
                        logger.debug("request cancelled: %s", params.get("reason"))
                        task.cancel()
                case _:
                    pass  # other notifications and stray responses carry nothing to act on
    finally:
        server.close()
        if session is not None:
            session.close()
        if pump is not None:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
        for task in list(tasks.values()):
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


class StdioTransport:
    """Launches an MCP server as a subprocess and talks to it over stdio.

    Args:
        command: The executable to run, as a name or path.
        args: Its arguments; paths are converted with :func:`os.fspath`.
        env: Environment variables for the server (default: inherit).
        cwd: Working directory for the server.
        stderr: Where the server's stderr goes (default: inherited from this process).
        shutdown_timeout: Seconds to wait for the server to exit after closing its stdin
            before terminating it, and again before killing it.
    """

    uses_http_headers = False

    def __init__(
        self,
        command: str | os.PathLike[str],
        args: Sequence[str | os.PathLike[str]] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        stderr: int | IO[Any] | None = None,
        shutdown_timeout: float = 5.0,
    ) -> None:
        self.command = os.fspath(command)
        self.args = [os.fspath(arg) for arg in args]
        self.env = dict(env) if env is not None else None
        self.cwd = cwd
        self.stderr = stderr
        self.shutdown_timeout = shutdown_timeout
        self._process: asyncio.subprocess.Process | None = None
        self._pipes: asyncio.SubprocessTransport | None = None
        self._reader: asyncio.Task[None] | None = None
        self._streams: dict[jsonrpc.RequestId, asyncio.Queue[Incoming | None]] = {}
        self._progress: dict[str | int, jsonrpc.RequestId] = {}
        #: Answers requests from initialize-based (2025-11-25) servers; set by the client.
        self.request_handler: RequestHandler | None = None
        self._replies: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("transport already started")
        loop = asyncio.get_running_loop()
        # Unlike create_subprocess_exec, this gives the transport that close() must close.
        self._pipes, protocol = await loop.subprocess_exec(
            lambda: asyncio.subprocess.SubprocessStreamProtocol(limit=MAX_LINE, loop=loop),
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self.stderr,
            env=self.env,
            cwd=self.cwd,
        )
        self._process = asyncio.subprocess.Process(self._pipes, protocol, loop)
        self._reader = asyncio.create_task(self._read())

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
            with contextlib.suppress(OSError):
                await process.stdin.wait_closed()
        try:
            await asyncio.wait_for(process.wait(), self.shutdown_timeout)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), self.shutdown_timeout)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        tasks = [*self._replies, *([self._reader] if self._reader is not None else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Unread output would otherwise keep the pipe open after the process has exited.
        if self._pipes is not None:
            self._pipes.close()

    async def _read(self) -> None:
        assert self._process is not None
        assert self._process.stdout is not None
        stdout = self._process.stdout
        try:
            while line := await stdout.readline():
                try:
                    message = jsonrpc.decode(line)
                except MCPError:
                    logger.warning("ignoring invalid message from server: %r", line[:200])
                    continue
                self._route(message)
        except ValueError:  # the stream limit was exceeded
            logger.error("server sent a message longer than %d bytes; disconnecting", MAX_LINE)
        finally:
            for queue in self._streams.values():
                queue.put_nowait(None)

    def _route(self, message: jsonrpc.Message) -> None:
        target: object = None
        match message:
            case jsonrpc.Response(id=id):
                target = id
            case jsonrpc.Notification(method="notifications/progress", params=params):
                token = params.get("progressToken")
                target = self._progress.get(token) if jsonrpc.is_request_id(token) else None
            case jsonrpc.Notification(params=params):
                meta = jsonrpc.as_object(params.get("_meta")) or {}
                target = meta.get(_SUBSCRIPTION_ID)
            case jsonrpc.Request():
                if self.request_handler is None:
                    logger.warning("ignoring request from server: servers must not send requests")
                else:
                    task = asyncio.create_task(self._reply(self.request_handler, message))
                    self._replies.add(task)
                    task.add_done_callback(self._replies.discard)
                return
        queue = self._streams.get(target) if jsonrpc.is_request_id(target) else None
        if queue is None:
            logger.debug("dropping unrelated message: %r", message)
            return
        queue.put_nowait(message)

    async def _reply(
        self,
        handler: Callable[[jsonrpc.Request], Awaitable[jsonrpc.Response]],
        request: jsonrpc.Request,
    ) -> None:
        response = await handler(request)
        with contextlib.suppress(ConnectionError):
            self._write(response)

    async def post(
        self,
        message: jsonrpc.Notification | jsonrpc.Response,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Send a notification or a response to a server request (2025-11-25)."""
        self._write(message)

    def _write(self, message: jsonrpc.Message) -> None:
        if self._process is None or self._process.stdin is None or self._process.stdin.is_closing():
            raise ConnectionClosedError("the server process is not running")
        self._process.stdin.write(jsonrpc.encode(message) + b"\n")

    @asynccontextmanager
    async def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AsyncGenerator[AsyncIterator[Incoming]]:
        if self._reader is not None and self._reader.done():
            raise ConnectionClosedError("the server closed the connection")
        if request.id in self._streams:
            raise ValueError(f"request id {request.id!r} is already in flight")
        queue: asyncio.Queue[Incoming | None] = asyncio.Queue()
        meta = request.params.get("_meta", {})
        token = meta.get("progressToken")
        self._streams[request.id] = queue
        if token is not None:
            self._progress[token] = request.id
        finished = False

        async def stream() -> AsyncGenerator[Incoming]:
            nonlocal finished
            while (message := await queue.get()) is not None:
                yield message
                if isinstance(message, jsonrpc.Response):
                    finished = True
                    return
            finished = True
            raise ConnectionClosedError("the server closed the connection")

        try:
            self._write(request)
            assert self._process is not None
            assert self._process.stdin is not None
            await self._process.stdin.drain()
            async with aclosing(stream()) as messages:
                yield messages
        finally:
            self._streams.pop(request.id, None)
            if token is not None:
                self._progress.pop(token, None)
            if not finished:
                with contextlib.suppress(ConnectionError):
                    self._write(
                        jsonrpc.Notification("notifications/cancelled", {"requestId": request.id})
                    )
