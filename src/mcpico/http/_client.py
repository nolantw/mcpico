"""Streamable HTTP client transport."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx2

from .. import jsonrpc
from .._transport import Incoming, RequestHandler
from ..errors import ConnectionClosedError, MCPError

__all__ = ["HttpTransport"]


_DEFAULT_TIMEOUT = httpx2.Timeout(30.0, read=None)  # streams may stay quiet for a long time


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
            yield self._messages(response, request.id)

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
    ) -> AsyncIterator[Incoming]:
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type == "text/event-stream" and response.is_success:
            async for event in httpx2.EventSource(response):
                if event.event not in ("", "message") or not event.data:
                    continue
                message = jsonrpc.decode(event.data)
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
