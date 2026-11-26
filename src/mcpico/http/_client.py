"""Streamable HTTP client transport."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx2

from .. import _jsonrpc as jsonrpc
from ..errors import ConnectionClosedError, MCPError

__all__ = ["HttpTransport"]

type Incoming = jsonrpc.Notification | jsonrpc.Response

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
        self.headers = dict(headers or {})
        self.auth = auth
        self._client = client
        self._owns_client = client is None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx2.AsyncClient(timeout=_DEFAULT_TIMEOUT, follow_redirects=False)

    async def close(self) -> None:
        client, self._client = self._client, None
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
            "MCP-Protocol-Version": str(meta.get("io.modelcontextprotocol/protocolVersion", "")),
            "Mcp-Method": request.method,
            **headers,
        }
        body = jsonrpc.encode(request)
        auth = self.auth if self.auth is not None else httpx2.USE_CLIENT_DEFAULT
        async with self._client.stream(
            "POST", self.url, content=body, headers=all_headers, auth=auth
        ) as response:
            yield _messages(response, request.id)


async def _messages(response: httpx2.Response, id: jsonrpc.RequestId) -> AsyncIterator[Incoming]:
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type == "text/event-stream" and response.is_success:
        async for event in httpx2.EventSource(response):
            if event.event not in ("", "message") or not event.data:
                continue
            message = jsonrpc.decode(event.data)
            if isinstance(message, jsonrpc.Request):
                continue  # servers must not send requests; ignore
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
