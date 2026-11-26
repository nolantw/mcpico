"""The stdio transport: newline-delimited JSON-RPC over a subprocess's standard streams."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import IO, TYPE_CHECKING, Any

from . import _jsonrpc as jsonrpc
from .errors import ConnectionClosedError, MCPError

if TYPE_CHECKING:
    from ._server import Server

__all__ = ["StdioTransport", "serve_stdio"]

logger = logging.getLogger("mcpico.stdio")

MAX_LINE = 32 * 1024 * 1024
_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"

type Incoming = jsonrpc.Notification | jsonrpc.Response


async def serve_stdio(
    server: Server, *, stdin: IO[bytes] | None = None, stdout: IO[bytes] | None = None
) -> None:
    """Serve ``server`` over stdin/stdout until stdin is closed."""
    reader = stdin or sys.stdin.buffer
    writer = stdout or sys.stdout.buffer
    tasks: dict[jsonrpc.RequestId, asyncio.Task[None]] = {}

    def write(message: jsonrpc.Message) -> None:
        # A synchronous write is atomic with respect to other tasks on the loop.
        writer.write(jsonrpc.encode(message) + b"\n")
        writer.flush()

    async def process(request: jsonrpc.Request) -> None:
        async def send(method: str, params: dict[str, Any]) -> None:
            write(jsonrpc.Notification(method, params))

        try:
            response = await server.handle(request, send)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("error handling %s", request.method)
            response = jsonrpc.Response(
                request.id, error=MCPError(-32603, f"Internal error: {exc}")
            )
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
        for task in list(tasks.values()):
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


class StdioTransport:
    """Launches an MCP server as a subprocess and talks to it over stdio.

    Args:
        command: The executable to run.
        args: Its arguments.
        env: Environment variables for the server (default: inherit).
        cwd: Working directory for the server.
        stderr: Where the server's stderr goes (default: inherited from this process).
        shutdown_timeout: Seconds to wait for the server to exit after closing its stdin
            before terminating it, and again before killing it.
    """

    uses_http_headers = False

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        stderr: int | IO[Any] | None = None,
        shutdown_timeout: float = 5.0,
    ) -> None:
        self.command = command
        self.args = list(args)
        self.env = dict(env) if env is not None else None
        self.cwd = cwd
        self.stderr = stderr
        self.shutdown_timeout = shutdown_timeout
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._streams: dict[jsonrpc.RequestId, asyncio.Queue[Incoming | None]] = {}
        self._progress: dict[str | int, jsonrpc.RequestId] = {}

    async def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("transport already started")
        self._process = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self.stderr,
            env=self.env,
            cwd=self.cwd,
            limit=MAX_LINE,
        )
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
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)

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
        finally:
            for queue in self._streams.values():
                queue.put_nowait(None)

    def _route(self, message: jsonrpc.Message) -> None:
        target: object = None
        match message:
            case jsonrpc.Response(id=id):
                target = id
            case jsonrpc.Notification(method="notifications/progress", params=params):
                target = self._progress.get(params.get("progressToken"))  # pyright: ignore[reportArgumentType]
            case jsonrpc.Notification(params=params):
                meta = params.get("_meta")
                target = meta.get(_SUBSCRIPTION_ID) if isinstance(meta, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            case jsonrpc.Request():
                logger.warning("ignoring request from server: servers must not send requests")
                return
        queue = self._streams.get(target)  # pyright: ignore[reportArgumentType]
        if queue is None:
            logger.debug("dropping unrelated message: %r", message)
            return
        queue.put_nowait(message)

    def _write(self, message: jsonrpc.Message) -> None:
        if self._process is None or self._process.stdin is None or self._process.stdin.is_closing():
            raise ConnectionClosedError("the server process is not running")
        self._process.stdin.write(jsonrpc.encode(message) + b"\n")

    @asynccontextmanager
    async def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AsyncGenerator[AsyncIterator[Incoming]]:
        if request.id in self._streams:
            raise ValueError(f"request id {request.id!r} is already in flight")
        queue: asyncio.Queue[Incoming | None] = asyncio.Queue()
        meta = request.params.get("_meta", {})
        token = meta.get("progressToken")
        self._streams[request.id] = queue
        if token is not None:
            self._progress[token] = request.id
        finished = False

        async def stream() -> AsyncIterator[Incoming]:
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
            yield stream()
        finally:
            self._streams.pop(request.id, None)
            if token is not None:
                self._progress.pop(token, None)
            if not finished:
                with contextlib.suppress(ConnectionError):
                    self._write(
                        jsonrpc.Notification("notifications/cancelled", {"requestId": request.id})
                    )
