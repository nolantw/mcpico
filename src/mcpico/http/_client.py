"""Streamable HTTP client transport."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import io
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import aclosing, asynccontextmanager

import httpx2

from .. import jsonrpc
from .._transport import Incoming, RequestHandler
from ..errors import ConnectionClosedError, MCPError, ProtocolViolationError

__all__ = ["HttpTransport"]


_DEFAULT_TIMEOUT = httpx2.Timeout(30.0, read=None)  # streams may stay quiet for a long time

_MAX_EVENT = 32 * 1024 * 1024


async def _events(response: httpx2.Response) -> AsyncGenerator[str]:
    """The data of each ``message`` event in an SSE response.

    ``httpx2.EventSource`` cannot be closed before its end without leaking the iterators
    it is built on.
    """
    utf8 = codecs.getincrementaldecoder("utf-8-sig")("replace")
    newlines = io.IncrementalNewlineDecoder(utf8, translate=True)
    kind, size = "", 0
    data: list[str] = []
    partial: list[str] = []  # the pieces of an unfinished line
    async with aclosing(response.aiter_bytes()) as chunks:
        async for chunk in chunks:
            head, *lines = newlines.decode(chunk).split("\n")
            partial.append(head)
            size += len(chunk)
            for following in lines:
                line = "".join(partial)
                partial = [following]
                if line:
                    name, _, value = line.partition(":")
                    value = value.removeprefix(" ")
                    if name == "data":
                        data.append(value)
                    elif name == "event":
                        kind = value
                    continue
                if any(data) and kind in ("", "message"):
                    yield "\n".join(data)
                kind, size = "", len(following)
                data = []
            if size > _MAX_EVENT:
                raise ProtocolViolationError(f"server sent an event over {_MAX_EVENT} bytes")


class HttpTransport:
    """Talks to an MCP server's Streamable HTTP endpoint.

    Args:
        url: The MCP endpoint, e.g. ``https://mcp.example.com/mcp``.
        headers: Extra headers sent with every request.
        auth: An :class:`httpx2.Auth`, e.g. :class:`mcpico.auth.client.OAuth`.
        client: Use this HTTP client instead of creating one. It is not closed.
    """

    uses_http_headers = True

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        auth: httpx2.Auth | None = None,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.url = url
        self.headers: dict[str, str] = dict(headers) if headers is not None else {}
        self.auth = auth
        self._client = client
        self._owns_client = client is None
        #: Answers requests from initialize-based (2025-11-25) servers; set by the client.
        self.request_handler: RequestHandler | None = None
        self._session_id: str | None = None
        self._version: str | None = None
        self._replies: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx2.AsyncClient(timeout=_DEFAULT_TIMEOUT, follow_redirects=False)

    async def close(self) -> None:
        client, self._client = self._client, None
        try:
            if self._session_id is not None and client is not None:
                auth = self.auth if self.auth is not None else httpx2.USE_CLIENT_DEFAULT
                with contextlib.suppress(httpx2.HTTPError):
                    await client.delete(self.url, headers=self._session_headers(), auth=auth)
        finally:
            self._session_id = None
            for task in self._replies:
                task.cancel()
            await asyncio.gather(*self._replies, return_exceptions=True)
            if client is not None and self._owns_client:
                await client.aclose()

    @asynccontextmanager
    async def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AsyncGenerator[AsyncIterator[Incoming]]:
        if self._client is None:
            raise RuntimeError("transport not started")
        meta = jsonrpc.as_object(request.params.get("_meta")) or {}
        all_headers = {
            **self.headers,
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            "Mcp-Method": request.method,
            **headers,
        }
        if (version := meta.get("io.modelcontextprotocol/protocolVersion")) is not None:
            all_headers["MCP-Protocol-Version"] = str(version)
        elif self._session_id is not None:
            all_headers["Mcp-Session-Id"] = self._session_id
        body = jsonrpc.encode(request)
        auth = self.auth if self.auth is not None else httpx2.USE_CLIENT_DEFAULT
        async with self._client.stream(
            "POST", self.url, content=body, headers=all_headers, auth=auth
        ) as response:
            if request.method == "initialize" and response.is_success:
                self._session_id = response.headers.get("mcp-session-id")
            async with aclosing(self._messages(response, request.id)) as messages:
                yield messages

    def _session_headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if self._session_id is not None:
            headers["Mcp-Session-Id"] = self._session_id
        if self._version is not None:
            headers["MCP-Protocol-Version"] = self._version
        return headers

    async def post(
        self,
        message: jsonrpc.Notification | jsonrpc.Response,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Send a notification or a response to a server request (2025-11-25).

        An ``MCP-Protocol-Version`` in ``headers`` is kept for the rest of the session.
        """
        if self._client is None:
            raise RuntimeError("transport not started")
        extra = dict(headers) if headers is not None else dict[str, str]()
        if "MCP-Protocol-Version" in extra:
            self._version = extra["MCP-Protocol-Version"]
        all_headers = {
            **self._session_headers(),
            **extra,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        auth = self.auth if self.auth is not None else httpx2.USE_CLIENT_DEFAULT
        response = await self._client.post(
            self.url, content=jsonrpc.encode(message), headers=all_headers, auth=auth
        )
        response.raise_for_status()

    def _reply(self, request: jsonrpc.Request) -> None:
        handler = self.request_handler
        if handler is None:
            return  # stateless servers must not send requests; ignore

        async def reply() -> None:
            await self.post(await handler(request))

        task = asyncio.create_task(reply())
        self._replies.add(task)
        task.add_done_callback(self._replies.discard)

    async def _messages(
        self, response: httpx2.Response, id: jsonrpc.RequestId
    ) -> AsyncGenerator[Incoming]:
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type == "text/event-stream" and response.is_success:
            async with aclosing(_events(response)) as events:
                async for data in events:
                    message = jsonrpc.decode(data)
                    if isinstance(message, jsonrpc.Request):
                        self._reply(message)
                        continue
                    if isinstance(message, jsonrpc.Response) and message.id not in (id, None):
                        continue
                    yield message
                    if isinstance(message, jsonrpc.Response):
                        return
            raise ConnectionClosedError("the response stream ended before the response")
        body = await response.aread()
        if content_type == "application/json" and body:
            with contextlib.suppress(MCPError):
                message = jsonrpc.decode(body)
                if isinstance(message, jsonrpc.Response):
                    yield message
                    return
        response.raise_for_status()
        raise MCPError(-32603, f"unexpected HTTP response: {response.status_code} {content_type!r}")
