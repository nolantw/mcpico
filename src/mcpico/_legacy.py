"""Serving initialize-based clients (protocol revision 2025-11-25).

The legacy protocol is stateful: ``initialize`` opens a session that fixes the
client's version and capabilities. Each later request is turned into a 2026-07-28
request carrying that metadata and processed by the same :class:`~mcpico.Server`
code, so tools, resources and prompts are shared. Results are stripped of fields
the old revision does not know, and an input request becomes a server-to-client
``elicitation/create`` request whose answer re-runs the handler.

The transports use this module only for requests without 2026-07-28 metadata;
removing it leaves the stateless protocol untouched.
"""

from __future__ import annotations

import asyncio
import itertools
import secrets
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import TYPE_CHECKING, Any

import msgspec

from . import jsonrpc
from ._server import (
    META_CLIENT_CAPABILITIES,
    META_CLIENT_INFO,
    META_PROTOCOL_VERSION,
    META_SERVER_INFO,
    _Listener,  # pyright: ignore[reportPrivateUsage]
)
from .errors import INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, MCPError
from .jsonrpc import JSONObject
from .types import (
    LEGACY_PROTOCOL_VERSIONS,
    ClientCapabilities,
    Implementation,
    SubscriptionFilter,
)

if TYPE_CHECKING:
    from ._server import Server
    from .auth import AccessToken

__all__ = ["LegacySession", "is_legacy", "legacy_versions"]

type Outgoing = jsonrpc.Request | jsonrpc.Notification
type Send = Callable[[Outgoing], Awaitable[None]]
type Run = Callable[[Send], Awaitable[jsonrpc.Response]]

_STATELESS_ONLY = frozenset({"server/discover", "subscriptions/listen"})
_NEW_RESULT_FIELDS = ("resultType", "ttlMs", "cacheScope")
_INPUT_FIELDS = ("inputResponses", "requestState")
MAX_INPUT_ROUNDS = 16


def legacy_versions(server: Server) -> tuple[str, ...]:
    """The initialize-based revisions ``server`` serves, newest first."""
    return tuple(v for v in server.protocol_versions if v in LEGACY_PROTOCOL_VERSIONS)


def is_legacy(message: jsonrpc.Request) -> bool:
    """Whether a request lacks the per-request metadata of the stateless revisions."""
    meta = jsonrpc.as_object(message.params.get("_meta")) or {}
    return META_PROTOCOL_VERSION not in meta


class LegacySession:
    """One initialized 2025-11-25 connection: a stdio process or an HTTP session."""

    def __init__(
        self, server: Server, request: jsonrpc.Request, access_token: AccessToken | None
    ) -> None:
        """Open a session from an ``initialize`` request. Raises :class:`MCPError`."""
        params = request.params
        requested = params.get("protocolVersion")
        versions = legacy_versions(server)
        # Version negotiation: echo a supported version, otherwise offer the latest one.
        self.version = requested if requested in versions else versions[0]
        try:
            self.capabilities = msgspec.convert(
                params.get("capabilities") or {}, ClientCapabilities
            )
            info = params.get("clientInfo")
            self.client_info = None if info is None else msgspec.convert(info, Implementation)
        except (msgspec.ValidationError, ValueError) as exc:
            raise MCPError(INVALID_PARAMS, f"Invalid params: {exc}") from None
        self.id = secrets.token_urlsafe(24)
        self.principal = access_token.principal if access_token else None
        self.last_used = time.monotonic()
        self._server = server
        self._ids = itertools.count(1)
        self._pending: dict[jsonrpc.RequestId, asyncio.Future[jsonrpc.Response]] = {}
        self._subscriptions: set[str] = set()
        self._listener: _Listener | None = None

    def initialize_result(self) -> JSONObject:
        server = self._server
        result: JSONObject = {
            "protocolVersion": self.version,
            "capabilities": msgspec.to_builtins(server.capabilities),
            "serverInfo": msgspec.to_builtins(server.info),
        }
        if server.instructions is not None:
            result["instructions"] = server.instructions
        return result

    async def handle(
        self, request: jsonrpc.Request, send: Send, *, access_token: AccessToken | None = None
    ) -> jsonrpc.Response:
        """Process one request; ``send`` delivers notifications and requests to the client."""
        self.last_used = time.monotonic()
        method, params = request.method, request.params
        try:
            if method == "initialize":
                raise MCPError(INVALID_REQUEST, "Invalid Request: already initialized")
            if method == "ping":
                return jsonrpc.Response(request.id, result={})
            if method in ("resources/subscribe", "resources/unsubscribe"):
                return jsonrpc.Response(request.id, result=self._subscribe(method, params))
            if method in _STATELESS_ONLY or not self._server._supports(method):  # pyright: ignore[reportPrivateUsage]
                raise MCPError(METHOD_NOT_FOUND, f"Method not found: {method}")
            return await self._dispatch(request, send, access_token)
        except MCPError as exc:
            return jsonrpc.Response(request.id, error=exc)

    async def _dispatch(
        self, request: jsonrpc.Request, send: Send, access_token: AccessToken | None
    ) -> jsonrpc.Response:
        meta: JSONObject = dict(jsonrpc.as_object(request.params.get("_meta")) or {})
        meta[META_PROTOCOL_VERSION] = self.version
        meta[META_CLIENT_CAPABILITIES] = msgspec.to_builtins(self.capabilities)
        if self.client_info is not None:
            meta[META_CLIENT_INFO] = msgspec.to_builtins(self.client_info)
        params: JSONObject = {**request.params, "_meta": meta}

        async def notify(method: str, params: JSONObject) -> None:
            await send(jsonrpc.Notification(method, params))

        for _ in range(MAX_INPUT_ROUNDS):
            current = jsonrpc.Request(request.id, request.method, params)
            response = await self._server.dispatch(current, notify, access_token=access_token)
            result = response.result
            if result is None or result.get("resultType") != "input_required":
                return self._downgrade(response)
            answers: JSONObject = {}
            for key, ask in (jsonrpc.as_object(result.get("inputRequests")) or {}).items():
                answers[key] = await self._ask(key, ask, send)
            params = {k: v for k, v in params.items() if k not in _INPUT_FIELDS}
            params["inputResponses"] = answers
            if (state := result.get("requestState")) is not None:
                params["requestState"] = state
        raise MCPError(INTERNAL_ERROR, f"{request.method} still needs input")

    async def _ask(self, key: str, ask: Any, send: Send) -> JSONObject:
        """Send one input request to the client and wait for its answer."""
        request = jsonrpc.as_object(ask) or {}
        params = dict(jsonrpc.as_object(request.get("params")) or {})
        if params.get("mode") == "url":
            params.setdefault("elicitationId", key)
        id = f"mcpico-{next(self._ids)}"
        future: asyncio.Future[jsonrpc.Response] = asyncio.Future()
        self._pending[id] = future
        try:
            await send(jsonrpc.Request(id, str(request.get("method")), params))
            response = await future
        finally:
            self._pending.pop(id, None)
        if response.error is not None:
            raise response.error
        assert response.result is not None
        return response.result

    def receive(self, response: jsonrpc.Response) -> None:
        """Deliver the client's response to a request this session sent."""
        future = self._pending.get(response.id) if response.id is not None else None
        if future is not None and not future.done():
            future.set_result(response)

    def _downgrade(self, response: jsonrpc.Response) -> jsonrpc.Response:
        if response.result is None:
            return response
        result = {k: v for k, v in response.result.items() if k not in _NEW_RESULT_FIELDS}
        meta = jsonrpc.as_object(result.pop("_meta", None)) or {}
        meta = {k: v for k, v in meta.items() if k != META_SERVER_INFO}
        if meta:
            result["_meta"] = meta
        return jsonrpc.Response(response.id, result=result)

    # --- Change notifications -----------------------------------------------------------

    def _subscribe(self, method: str, params: JSONObject) -> JSONObject:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise MCPError(INVALID_PARAMS, "Invalid params: 'uri' must be a string")
        if self._server.capabilities.resources is None:
            raise MCPError(METHOD_NOT_FOUND, f"Method not found: {method}")
        if method == "resources/subscribe":
            self._subscriptions.add(uri)
        else:
            self._subscriptions.discard(uri)
        if self._listener is not None:
            self._listener.filter = self._filter()
        return {}

    def _filter(self) -> SubscriptionFilter:
        caps = self._server.capabilities
        return SubscriptionFilter(
            tools_list_changed=caps.tools is not None or None,
            prompts_list_changed=caps.prompts is not None or None,
            resources_list_changed=caps.resources is not None or None,
            resource_subscriptions=sorted(self._subscriptions) or None,
        )

    async def notifications(self) -> AsyncGenerator[jsonrpc.Notification]:
        """List-change and resource-update notifications, until the server closes."""
        listener = _Listener(self._filter(), asyncio.Queue())
        self._listener = listener
        self._server._listeners.add(listener)  # pyright: ignore[reportPrivateUsage]
        try:
            while (item := await listener.queue.get()) is not None:
                yield jsonrpc.Notification(*item)
        finally:
            self._server._listeners.discard(listener)  # pyright: ignore[reportPrivateUsage]
            if self._listener is listener:
                self._listener = None

    def close(self) -> None:
        """End the notification stream and fail requests waiting for the client."""
        if self._listener is not None:
            self._listener.queue.put_nowait(None)
        for future in self._pending.values():
            if not future.done():
                future.cancel()
