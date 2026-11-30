"""The MCP client."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable
from contextlib import aclosing, asynccontextmanager
from typing import Any, Literal, Self

import msgspec

from . import jsonrpc
from ._headers import encode_value, header_params
from ._schema import SchemaError, Validator
from ._transport import SessionTransport, Transport
from .errors import (
    HEADER_MISMATCH,
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    ConnectionClosedError,
    MCPError,
    ProtocolViolationError,
    RequestTimeoutError,
    UnsupportedVersionError,
)
from .jsonrpc import JSONObject
from .types import (
    LATEST_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSIONS,
    SUPPORTED_PROTOCOL_VERSIONS,
    CallToolResult,
    ClientCapabilities,
    CompleteResult,
    Completion,
    DiscoverResult,
    ElicitationCapability,
    ElicitRequest,
    ElicitResult,
    GetPromptResult,
    Implementation,
    InputRequiredResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    Notification,
    Prompt,
    PromptReference,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    ResourceTemplateReference,
    ServerCapabilities,
    SubscriptionFilter,
    Tool,
)

__all__ = ["Client", "ElicitationHandler", "ProgressHandler", "Subscription"]

logger = logging.getLogger("mcpico.client")

type ElicitationHandler = Callable[[ElicitRequest], Awaitable[ElicitResult] | ElicitResult]
# How the server is spoken to: not yet known, per-request metadata, or an
# initialize session (2025-11-25).
type _Era = Literal["unknown", "stateless", "session"]
type ProgressHandler = Callable[[float, float | None, str | None], Awaitable[None] | None]

_INPUT_METHODS = frozenset({"tools/call", "resources/read", "prompts/get"})
_NAME_PARAM = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}
#: Seconds to wait for the answer to the ``server/discover`` probe.
_PROBE_TIMEOUT = 10.0


class Subscription:
    """An open ``subscriptions/listen`` stream. Iterate it to receive notifications."""

    def __init__(
        self, acknowledged: SubscriptionFilter, stream: AsyncIterator[Notification]
    ) -> None:
        #: The notification types the server agreed to send.
        self.acknowledged = acknowledged
        self._stream = stream

    def __aiter__(self) -> AsyncIterator[Notification]:
        return self._stream


class Client:
    """A client for one MCP server, reached through a :class:`~mcpico.Transport`.

    Use it as an async context manager::

        async with Client(StdioTransport("python", ["server.py"])) as client:
            tools = await client.list_tools()
            result = await client.call_tool("add", {"a": 1, "b": 2})

    Args:
        transport: How to reach the server.
        name: Client name sent with every request.
        version: Client version sent with every request.
        elicitation: Called when the server needs user input. Declares the
            elicitation capability when given.
        elicitation_modes: Elicitation modes the handler supports.
        timeout: Default seconds to wait for a response (``None``: forever).
        max_input_rounds: Most retries with user input for one call.
        protocol_versions: Protocol revisions to speak (default: all). The client
            probes with ``server/discover`` and falls back to an ``initialize``
            session (2025-11-25) when the server does not understand it. The stdio
            and Streamable HTTP transports support both.
    """

    def __init__(
        self,
        transport: Transport,
        *,
        name: str = "mcpico",
        version: str = "0.0.0",
        elicitation: ElicitationHandler | None = None,
        elicitation_modes: Iterable[Literal["form", "url"]] = ("form",),
        timeout: float | None = 60.0,
        max_input_rounds: int = 8,
        protocol_versions: Iterable[str] | None = None,
    ) -> None:
        self.transport = transport
        self.info = Implementation(name=name, version=version)
        self.timeout = timeout
        self.max_input_rounds = max_input_rounds
        self._elicitation = elicitation
        modes = set(elicitation_modes)
        if not modes or not modes <= {"form", "url"}:
            raise ValueError("elicitation_modes must be a non-empty subset of ('form', 'url')")
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_input_rounds < 0:
            raise ValueError("max_input_rounds must be >= 0")
        self.capabilities = ClientCapabilities(
            elicitation=ElicitationCapability(
                form={} if "form" in modes else None, url={} if "url" in modes else None
            )
            if elicitation is not None
            else None
        )
        self._ids = itertools.count(1)
        self._tools: dict[str, Tool] = {}
        self._started = False
        known = (*SUPPORTED_PROTOCOL_VERSIONS, *LEGACY_PROTOCOL_VERSIONS)
        wanted = set(known if protocol_versions is None else protocol_versions)
        if not wanted or not wanted <= set(known):
            raise ValueError(f"protocol_versions must be a non-empty subset of {known}")
        #: Protocol revisions this client may speak, newest first.
        self.protocol_versions = tuple(v for v in known if v in wanted)
        stateless = [v for v in self.protocol_versions if v in SUPPORTED_PROTOCOL_VERSIONS]
        legacy = [v for v in self.protocol_versions if v in LEGACY_PROTOCOL_VERSIONS]
        self._version = stateless[0] if stateless else LATEST_PROTOCOL_VERSION
        self._era: _Era = (
            "unknown" if stateless and legacy else "stateless" if stateless else "session"
        )
        self._negotiation = asyncio.Lock()
        self._initialized: JSONObject = {}

    async def __aenter__(self) -> Self:
        await self.transport.start()
        self._started = True
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._started = False
        await self.transport.close()

    # --- Low-level request API ----------------------------------------------------------

    def _meta(self, extra: JSONObject | None = None) -> JSONObject:
        meta: JSONObject = {
            "io.modelcontextprotocol/protocolVersion": self._version,
            "io.modelcontextprotocol/clientInfo": msgspec.to_builtins(self.info),
            "io.modelcontextprotocol/clientCapabilities": msgspec.to_builtins(self.capabilities),
        }
        return meta | (extra or {})

    def _headers(self, method: str, params: JSONObject) -> dict[str, str]:
        if not self.transport.uses_http_headers:
            return {}
        headers: dict[str, str] = {}
        if (field := _NAME_PARAM.get(method)) is not None and isinstance(params.get(field), str):
            headers["Mcp-Name"] = encode_value(params[field])
        if method == "tools/call" and (tool := self._tools.get(params.get("name", ""))) is not None:
            for param in header_params(tool.input_schema):
                value = param.lookup(params.get("arguments"))
                if isinstance(value, str | int | bool):
                    headers[param.header] = encode_value(value)
        return headers

    async def request(
        self,
        method: str,
        params: JSONObject | None = None,
        *,
        timeout: float | None = None,
        progress: ProgressHandler | None = None,
    ) -> JSONObject:
        """Send a request, completing any input rounds, and return the raw result.

        ``timeout`` applies to each round trip; ``None`` uses the client's default.
        """
        if not self._started:
            raise RuntimeError("use the client as an async context manager first")
        params = dict(params or {})
        timeout = timeout if timeout is not None else self.timeout
        await self._negotiate()
        for _ in range(self.max_input_rounds + 1):
            result = await self._round_trip(method, params, timeout, progress)
            kind = result.get("resultType", "complete")
            if kind == "complete":
                return result
            if kind != "input_required" or method not in _INPUT_METHODS:
                raise ProtocolViolationError(f"unexpected resultType {kind!r} for {method}")
            try:
                interim = msgspec.convert(result, InputRequiredResult)
            except (msgspec.ValidationError, ValueError) as exc:
                raise ProtocolViolationError(f"malformed InputRequiredResult: {exc}") from None
            params.pop("inputResponses", None)
            params.pop("requestState", None)
            if interim.input_requests is not None:
                params["inputResponses"] = await self._fulfil(interim)
            if interim.request_state is not None:
                params["requestState"] = interim.request_state
        raise MCPError(-32603, f"{method} still needs input after {self.max_input_rounds} rounds")

    async def _fulfil(self, interim: InputRequiredResult) -> JSONObject:
        responses: JSONObject = {}
        for key, request in (interim.input_requests or {}).items():
            responses[key] = await self._answer(request.method, request.params)
        return responses

    async def _answer(self, method: str, params: JSONObject) -> JSONObject:
        """Answer one server request for user input."""
        if method != "elicitation/create" or self._elicitation is None:
            raise ProtocolViolationError(f"server asked for undeclared capability {method!r}")
        try:
            elicit = msgspec.convert(params, ElicitRequest)
        except (msgspec.ValidationError, ValueError) as exc:
            raise ProtocolViolationError(f"malformed elicitation request: {exc}") from None
        cap = self.capabilities.elicitation
        if cap is None or (cap.url if elicit.mode == "url" else cap.form) is None:
            raise ProtocolViolationError(f"server used unsupported {elicit.mode} mode elicitation")
        answer = self._elicitation(elicit)
        if inspect.isawaitable(answer):
            answer = await answer
        if answer.action == "accept" and elicit.requested_schema is not None:
            try:
                errors = Validator(elicit.requested_schema).errors(answer.content or {})
            except SchemaError as exc:
                raise ProtocolViolationError(f"server sent an invalid schema: {exc}") from None
            if errors:
                raise ValueError(f"elicitation answer does not match the schema: {errors}")
        result: JSONObject = msgspec.to_builtins(answer)
        return result

    async def _round_trip(
        self,
        method: str,
        params: JSONObject,
        timeout: float | None,
        progress: ProgressHandler | None,
    ) -> JSONObject:
        try:
            return await self._exchange(method, params, timeout, progress)
        except UnsupportedVersionError as exc:
            choices = [v for v in self.protocol_versions if v in SUPPORTED_PROTOCOL_VERSIONS]
            version = next((v for v in choices if v in exc.supported), None)
            if version is None or self._era == "session":
                raise
            self._version = version  # retried once; a second rejection propagates
            return await self._exchange(method, params, timeout, progress)

    async def _exchange(
        self,
        method: str,
        params: JSONObject,
        timeout: float | None,
        progress: ProgressHandler | None,
    ) -> JSONObject:
        request_id = next(self._ids)
        extra = {"progressToken": request_id} if progress is not None else None
        headers = self._headers(method, params)
        if self._era != "session":
            request = jsonrpc.Request(request_id, method, params | {"_meta": self._meta(extra)})
        else:
            request = jsonrpc.Request(
                request_id, method, params | ({"_meta": extra} if extra is not None else {})
            )
            if method != "initialize":
                headers["MCP-Protocol-Version"] = self._version
        try:
            async with asyncio.timeout(timeout):
                async with self.transport.send(request, headers) as stream:
                    async for message in stream:
                        if isinstance(message, jsonrpc.Response):
                            if message.error is not None:
                                raise message.error
                            assert message.result is not None
                            return message.result
                        if message.method == "notifications/progress" and progress is not None:
                            p = message.params
                            outcome = progress(
                                p.get("progress", 0), p.get("total"), p.get("message")
                            )
                            if inspect.isawaitable(outcome):
                                await outcome
        except TimeoutError:
            raise RequestTimeoutError(f"{method} timed out after {timeout} seconds") from None
        raise ConnectionClosedError(f"no response to {method}")

    # --- Protocol negotiation -----------------------------------------------------------

    async def _negotiate(self) -> None:
        """Settle the server's protocol era once: stateless, or an initialize session."""
        if self._era == "stateless" or self._initialized:
            return
        async with self._negotiation:
            if self._era == "unknown":
                self._era = await self._probe()
            if self._era == "session" and not self._initialized:
                await self._initialize()

    async def _probe(self) -> _Era:
        """Ask for ``server/discover``; a server that does not understand it needs a session."""
        timeout = _PROBE_TIMEOUT if self.timeout is None else min(self.timeout, _PROBE_TIMEOUT)
        try:
            await self._round_trip("server/discover", {}, timeout, None)
        except UnsupportedVersionError as exc:
            legacy = any(v in LEGACY_PROTOCOL_VERSIONS for v in exc.supported)
            return "session" if legacy else "stateless"
        except MCPError as exc:
            stateless = exc.code in (HEADER_MISMATCH, MISSING_REQUIRED_CLIENT_CAPABILITY)
            return "stateless" if stateless else "session"
        except asyncio.CancelledError:
            raise
        except Exception:  # an older server may answer with anything: fall back
            logger.debug("server/discover failed; trying initialize", exc_info=True)
            return "session"
        return "stateless"

    async def _initialize(self) -> None:
        versions = [v for v in self.protocol_versions if v in LEGACY_PROTOCOL_VERSIONS]
        transport = self.transport
        if not versions:
            raise MCPError(
                INTERNAL_ERROR,
                "the server does not speak the client's protocol versions "
                f"({', '.join(self.protocol_versions)})",
            )
        if not isinstance(transport, SessionTransport):
            raise MCPError(
                INTERNAL_ERROR,
                f"the server needs protocol {versions[0]}, which "
                f"{type(transport).__name__} cannot carry (it is not a SessionTransport)",
            )
        self._version = versions[0]
        params: JSONObject = {
            "protocolVersion": versions[0],
            "capabilities": msgspec.to_builtins(self.capabilities),
            "clientInfo": msgspec.to_builtins(self.info),
        }
        result = await self._exchange("initialize", params, self.timeout, None)
        version = result.get("protocolVersion")
        if not isinstance(version, str) or version not in versions:
            raise UnsupportedVersionError(
                f"the server offered protocol version {version!r}",
                {"supported": [version], "requested": versions[0]},
            )
        self._version = version
        self._initialized = result
        transport.request_handler = self._serve_request
        await transport.post(
            jsonrpc.Notification("notifications/initialized"),
            {"MCP-Protocol-Version": self._version},
        )

    async def _serve_request(self, request: jsonrpc.Request) -> jsonrpc.Response:
        """Answer a request from an initialize-based server (elicitation, ping)."""
        try:
            if request.method == "ping":
                return jsonrpc.Response(request.id, result={})
            if request.method != "elicitation/create":
                raise MCPError(METHOD_NOT_FOUND, f"Method not found: {request.method}")
            result = await self._answer(request.method, request.params)
            return jsonrpc.Response(request.id, result=result)
        except MCPError as exc:
            return jsonrpc.Response(request.id, error=exc)
        except Exception as exc:
            return jsonrpc.Response(request.id, error=MCPError(INTERNAL_ERROR, str(exc)))

    # --- Server discovery ---------------------------------------------------------------

    async def discover(self) -> DiscoverResult:
        """Fetch the server's supported versions, capabilities and instructions."""
        await self._negotiate()
        if self._era == "session":
            result = self._initialized
            return DiscoverResult(
                supported_versions=[self._version],
                capabilities=_convert(result.get("capabilities") or {}, ServerCapabilities),
                instructions=result.get("instructions"),
            )
        return _convert(await self.request("server/discover"), DiscoverResult)

    # --- Tools --------------------------------------------------------------------------

    async def list_tools(self) -> list[Tool]:
        """List all tools, following pagination."""
        tools: list[Tool] = []
        async for page in self._pages("tools/list", ListToolsResult):
            tools.extend(page.tools)
        if self.transport.uses_http_headers:
            tools = [tool for tool in tools if _valid_header_tool(tool)]
        self._tools = {tool.name: tool for tool in tools}
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: JSONObject | None = None,
        *,
        timeout: float | None = None,
        progress: ProgressHandler | None = None,
    ) -> CallToolResult:
        """Call a tool. Tool failures come back with ``is_error=True``, not as exceptions."""
        params: JSONObject = {"name": name, "arguments": arguments or {}}
        try:
            raw = await self.request("tools/call", params, timeout=timeout, progress=progress)
        except MCPError as exc:
            if exc.code != HEADER_MISMATCH or not self.transport.uses_http_headers:
                raise
            await self.list_tools()  # the tool's x-mcp-header annotations may have changed
            raw = await self.request("tools/call", params, timeout=timeout, progress=progress)
        result = _convert(raw, CallToolResult)
        tool = self._tools.get(name)
        if tool is not None and tool.output_schema is not None and not result.is_error:
            errors = Validator(tool.output_schema).errors(result.structured_content)
            if errors:
                raise ProtocolViolationError(
                    f"tool {name!r} returned invalid structured content: {errors}"
                )
        return result

    # --- Resources ----------------------------------------------------------------------

    async def list_resources(self) -> list[Resource]:
        """List all resources, following pagination."""
        return [
            r
            async for page in self._pages("resources/list", ListResourcesResult)
            for r in page.resources
        ]

    async def list_resource_templates(self) -> list[ResourceTemplate]:
        """List all resource templates, following pagination."""
        pages = self._pages("resources/templates/list", ListResourceTemplatesResult)
        return [t async for page in pages for t in page.resource_templates]

    async def read_resource(self, uri: str, *, timeout: float | None = None) -> ReadResourceResult:
        """Read the resource at ``uri``."""
        return _convert(
            await self.request("resources/read", {"uri": uri}, timeout=timeout), ReadResourceResult
        )

    # --- Prompts ------------------------------------------------------------------------

    async def list_prompts(self) -> list[Prompt]:
        """List all prompts, following pagination."""
        return [
            p async for page in self._pages("prompts/list", ListPromptsResult) for p in page.prompts
        ]

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
        *,
        timeout: float | None = None,
    ) -> GetPromptResult:
        """Render a prompt with the given arguments."""
        params: JSONObject = {"name": name, "arguments": arguments or {}}
        return _convert(await self.request("prompts/get", params, timeout=timeout), GetPromptResult)

    # --- Completion ---------------------------------------------------------------------

    async def complete(
        self,
        ref: PromptReference | ResourceTemplateReference,
        argument: str,
        value: str,
        context: dict[str, str] | None = None,
    ) -> Completion:
        """Ask for completions of a prompt or resource template argument."""
        params: JSONObject = {
            "ref": msgspec.to_builtins(ref),
            "argument": {"name": argument, "value": value},
        }
        if context is not None:
            params["context"] = {"arguments": context}
        return _convert(
            await self.request("completion/complete", params), CompleteResult
        ).completion

    # --- Subscriptions ------------------------------------------------------------------

    @asynccontextmanager
    async def listen(
        self,
        *,
        tools: bool = False,
        prompts: bool = False,
        resources: bool = False,
        resource_uris: Iterable[str] = (),
    ) -> AsyncGenerator[Subscription]:
        """Open a change-notification stream::

            async with client.listen(tools=True) as subscription:
                async for notification in subscription:
                    ...

        The stream ends when the context exits or the server closes it.
        """
        requested = SubscriptionFilter(
            tools_list_changed=tools or None,
            prompts_list_changed=prompts or None,
            resources_list_changed=resources or None,
            resource_subscriptions=list(resource_uris) or None,
        )
        await self._negotiate()
        if self._era == "session":
            raise MCPError(METHOD_NOT_FOUND, "subscriptions/listen needs protocol 2026-07-28")
        request_id = next(self._ids)
        params = {"notifications": msgspec.to_builtins(requested), "_meta": self._meta()}
        request = jsonrpc.Request(request_id, "subscriptions/listen", params)
        async with self.transport.send(request, {}) as stream:
            iterator = aiter(stream)
            try:
                async with asyncio.timeout(self.timeout):
                    first = await anext(iterator)
            except StopAsyncIteration:
                raise ConnectionClosedError("subscription closed before acknowledgement") from None
            if isinstance(first, jsonrpc.Response):
                if first.error is not None:
                    raise first.error
                raise ProtocolViolationError("subscription ended before acknowledgement")
            if first.method != "notifications/subscriptions/acknowledged":
                raise ProtocolViolationError(f"expected acknowledgement, got {first.method}")
            acknowledged = _convert(first.params.get("notifications") or {}, SubscriptionFilter)

            async def notifications() -> AsyncGenerator[Notification]:
                async for message in iterator:
                    if isinstance(message, jsonrpc.Response):
                        if message.error is not None:
                            raise message.error
                        return
                    if message.method == "notifications/cancelled":
                        continue  # the server is closing; its response follows
                    params = {k: v for k, v in message.params.items() if k != "_meta"}
                    yield Notification(method=message.method, params=params)

            async with aclosing(notifications()) as received:
                yield Subscription(acknowledged, received)

    # --- Helpers ------------------------------------------------------------------------

    async def _pages[
        R: ListToolsResult | ListResourcesResult | ListResourceTemplatesResult | ListPromptsResult
    ](self, method: str, result_type: type[R]) -> AsyncIterator[R]:
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            page = _convert(
                await self.request(method, {"cursor": cursor} if cursor is not None else {}),
                result_type,
            )
            yield page
            cursor = page.next_cursor
            if cursor is None:
                return
            if cursor in seen:
                raise ProtocolViolationError(f"{method} repeated the cursor {cursor!r}")
            seen.add(cursor)


def _convert[T](raw: Any, tp: type[T]) -> T:
    try:
        return msgspec.convert(raw, tp)
    except (msgspec.ValidationError, ValueError) as exc:
        raise ProtocolViolationError(f"malformed {tp.__name__}: {exc}") from None


def _valid_header_tool(tool: Tool) -> bool:
    try:
        header_params(tool.input_schema)
    except ValueError as exc:
        logger.warning("ignoring tool %r with invalid x-mcp-header: %s", tool.name, exc)
        return False
    return True
