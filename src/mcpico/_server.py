"""The transport-independent MCP server."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, TypeIs, Unpack, overload

import msgspec

from . import jsonrpc
from ._context import INPUT_METHODS, Context, InputRequired, SendNotification
from ._functions import (
    Signature,
    derive_input_schema,
    description_of,
    inspect_function,
    is_unstructured,
    json_schema,
)
from ._headers import HeaderParam, header_params
from ._schema import SchemaError, Validator
from ._state import StateSigner
from ._uri_template import UriTemplate
from .auth import AccessToken, InsufficientScopeError, ProtectedResource
from .errors import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    MCPError,
    UnsupportedVersionError,
)
from .jsonrpc import JSONObject
from .types import (
    LEGACY_PROTOCOL_VERSIONS,
    SUPPORTED_PROTOCOL_VERSIONS,
    AudioContent,
    CacheScope,
    CallToolResult,
    ClientCapabilities,
    CompleteResult,
    Completion,
    ContentBlock,
    DiscoverResult,
    EmbeddedResource,
    GetPromptResult,
    Icon,
    ImageContent,
    Implementation,
    InputRequiredResult,
    ListPromptsResult,
    ListResourcesResult,
    ListResourceTemplatesResult,
    ListToolsResult,
    Prompt,
    PromptArgument,
    PromptMessage,
    PromptReference,
    PromptsCapability,
    ReadResourceResult,
    Resource,
    ResourceContents,
    ResourceLink,
    ResourcesCapability,
    ResourceTemplate,
    ResourceTemplateReference,
    ServerCapabilities,
    SubscriptionFilter,
    TextContent,
    Tool,
    ToolAnnotations,
    ToolsCapability,
)

__all__ = ["CompletionHandler", "HttpOptions", "Server"]

logger = logging.getLogger("mcpico")

type CompletionHandler = Callable[
    [PromptReference | ResourceTemplateReference, str, str, dict[str, str]],
    Awaitable[list[str] | Completion] | list[str] | Completion,
]


class HttpOptions(TypedDict, total=False):
    """The options of :func:`mcpico.http.serve_async`, as taken by :meth:`Server.run`."""

    host: str
    port: int
    path: str
    allowed_origins: Iterable[str]
    auth: ProtectedResource | None
    ping: float
    ssl_cert: str | os.PathLike[str] | None
    ssl_key: str | os.PathLike[str] | None
    ready: asyncio.Event | None


META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
META_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"
MAX_COMPLETION_VALUES = 100


@dataclass(frozen=True, slots=True)
class _ToolEntry:
    tool: Tool
    signature: Signature
    validator: Validator | None  # for hand-written input schemas
    output_validator: Validator | None  # for hand-written output schemas
    structured: bool
    headers: tuple[HeaderParam, ...]


@dataclass(frozen=True, slots=True)
class _ResourceEntry:
    resource: Resource
    signature: Signature


@dataclass(frozen=True, slots=True)
class _TemplateEntry:
    template: ResourceTemplate
    uri_template: UriTemplate
    signature: Signature


@dataclass(frozen=True, slots=True)
class _PromptEntry:
    prompt: Prompt
    signature: Signature


@dataclass(slots=True, eq=False)
class _Listener:
    filter: SubscriptionFilter
    queue: asyncio.Queue[tuple[str, JSONObject] | None]


def _bad_params(exc: msgspec.ValidationError | ValueError) -> MCPError:
    return MCPError(INVALID_PARAMS, f"Invalid params: {exc}")


class Server:
    """An MCP server exposing tools, resources and prompts.

    Register handlers with the :meth:`tool`, :meth:`resource`, :meth:`prompt` and
    :meth:`completion` decorators, then serve it with :meth:`run`, or mount
    :func:`mcpico.http.create_app` in an ASGI application.

    Args:
        name: Server name reported to clients.
        version: Server version reported to clients.
        instructions: Guidance for models on how to use this server.
        ttl_ms: Default cache freshness hint for list and read results.
        cache_scope: Default cache scope. Use ``"public"`` only when results never
            depend on who is asking.
        page_size: Split list results into pages of this size (``None``: one page).
        state_secret: Key used to sign ``requestState``. Set the same secret on every
            instance behind a load balancer; a random key is used otherwise.
        state_ttl: Seconds a ``requestState`` stays valid.
        protocol_versions: Protocol revisions to serve (default: all). Both the
            stateless 2026-07-28 revision and the initialize-based 2025-11-25 revision
            are served from the same registrations and endpoint.
    """

    def __init__(
        self,
        name: str,
        version: str = "0.0.0",
        *,
        title: str | None = None,
        description: str | None = None,
        website_url: str | None = None,
        icons: list[Icon] | None = None,
        instructions: str | None = None,
        ttl_ms: int = 0,
        cache_scope: CacheScope = "private",
        page_size: int | None = None,
        state_secret: bytes | None = None,
        state_ttl: float = 600.0,
        protocol_versions: Iterable[str] | None = None,
    ) -> None:
        if ttl_ms < 0:
            raise ValueError("ttl_ms must be >= 0")
        if page_size is not None and page_size < 1:
            raise ValueError("page_size must be positive")
        self.info = Implementation(
            name=name,
            version=version,
            title=title,
            description=description,
            website_url=website_url,
            icons=icons,
        )
        self.instructions = instructions
        self.ttl_ms = ttl_ms
        self.cache_scope: CacheScope = cache_scope
        self.page_size = page_size
        self._signer = StateSigner(state_secret, state_ttl)
        known = (*SUPPORTED_PROTOCOL_VERSIONS, *LEGACY_PROTOCOL_VERSIONS)
        versions = tuple(dict.fromkeys(known if protocol_versions is None else protocol_versions))
        if not versions or not set(versions) <= set(known):
            raise ValueError(f"protocol_versions must be a non-empty subset of {known}")
        #: Protocol revisions served, newest first.
        self.protocol_versions = tuple(v for v in known if v in versions)
        self._tools: dict[str, _ToolEntry] = {}
        self._resources: dict[str, _ResourceEntry] = {}
        self._templates: dict[str, _TemplateEntry] = {}
        self._prompts: dict[str, _PromptEntry] = {}
        self._completion: CompletionHandler | None = None
        self._listeners: set[_Listener] = set()
        self._handlers: dict[str, Callable[[Context, JSONObject], Awaitable[msgspec.Struct]]] = {
            "server/discover": self._discover,
            "tools/list": self._list_tools,
            "tools/call": self._call_tool,
            "resources/list": self._list_resources,
            "resources/templates/list": self._list_resource_templates,
            "resources/read": self._read_resource,
            "prompts/list": self._list_prompts,
            "prompts/get": self._get_prompt,
            "completion/complete": self._complete,
        }

    # --- Registration -------------------------------------------------------------------

    @overload
    def tool[F: Callable[..., Any]](self, fn: F, /) -> F: ...
    @overload
    def tool[F: Callable[..., Any]](
        self,
        fn: None = None,
        /,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
        input_schema: JSONObject | None = None,
        output_schema: JSONObject | None = None,
    ) -> Callable[[F], F]: ...
    def tool[F: Callable[..., Any]](
        self,
        fn: F | None = None,
        /,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
        input_schema: JSONObject | None = None,
        output_schema: JSONObject | None = None,
    ) -> F | Callable[[F], F]:
        """Register a function as a tool.

        The input schema is derived from the parameter annotations and the output
        schema from the return annotation, unless given explicitly. Returning ``str``,
        content blocks or a :class:`~mcpico.types.CallToolResult` produces
        unstructured content; any other type produces structured content. Raising an
        exception reports a tool execution error to the model; raise
        :class:`~mcpico.MCPError` to return a protocol error instead.
        """

        def register(fn: F) -> F:
            self.add_tool(
                fn,
                name=name,
                title=title,
                description=description,
                annotations=annotations,
                icons=icons,
                meta=meta,
                input_schema=input_schema,
                output_schema=output_schema,
            )
            return fn

        return register if fn is None else register(fn)

    def add_tool(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
        input_schema: JSONObject | None = None,
        output_schema: JSONObject | None = None,
    ) -> Tool:
        """Register a tool, replacing any of the same name. See :meth:`tool`."""
        name = _name_of(fn, name)
        signature = inspect_function(fn, name=name, typed=input_schema is None)
        validator = Validator(input_schema) if input_schema is not None else None
        if input_schema is not None and input_schema.get("type") != "object":
            raise SchemaError(f"tool {name!r}: input schema must have type 'object'")
        output_validator = Validator(output_schema) if output_schema is not None else None
        returns = signature.hints.get("return", Any)
        structured = output_schema is not None or not is_unstructured(returns)
        if structured and output_schema is None and returns is not Any:
            output_schema = json_schema(returns)
        schema = input_schema if input_schema is not None else derive_input_schema(signature)
        tool = Tool(
            name=name,
            title=title,
            description=description if description is not None else description_of(fn),
            input_schema=schema,
            output_schema=output_schema,
            annotations=annotations,
            icons=icons,
            meta=meta,
        )
        try:
            headers = tuple(header_params(schema))
        except ValueError as exc:
            raise SchemaError(f"tool {name!r}: {exc}") from None
        self._tools[name] = _ToolEntry(
            tool, signature, validator, output_validator, structured, headers
        )
        self.notify_tools_changed()
        return tool

    def remove_tool(self, name: str) -> None:
        """Remove a tool. Raises :class:`KeyError` if it does not exist."""
        del self._tools[name]
        self.notify_tools_changed()

    def resource[F: Callable[..., Any]](
        self,
        uri: str,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        size: int | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
    ) -> Callable[[F], F]:
        """Register a function as a resource, or as a resource template.

        A ``uri`` containing ``{variable}`` (one path segment) or ``{+variable}``
        (any text) placeholders registers a template; each variable is passed to the
        function as the keyword argument of the same name, converted to its
        annotated type. The function returns ``str`` (text), ``bytes`` (binary),
        :class:`~mcpico.types.ResourceContents` or a list of them.
        """

        def register(fn: F) -> F:
            self.add_resource(
                fn,
                uri,
                name=name,
                title=title,
                description=description,
                mime_type=mime_type,
                size=size,
                icons=icons,
                meta=meta,
            )
            return fn

        return register

    def add_resource(
        self,
        fn: Callable[..., Any],
        uri: str,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        size: int | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
    ) -> Resource | ResourceTemplate:
        """Register a resource or template, replacing any at ``uri``. See :meth:`resource`."""
        name = _name_of(fn, name)
        if description is None:
            description = description_of(fn)
        signature = inspect_function(fn, name=name)
        template = UriTemplate(uri)
        params = {p.name for p in signature.params}
        entry: Resource | ResourceTemplate
        if template.is_template:
            required = {p.name for p in signature.params if p.default is p.empty}
            if not required <= set(template.variables) or not set(template.variables) <= params:
                raise TypeError(
                    f"resource {name!r}: parameters {sorted(params)} do not match "
                    f"template variables {template.variables}"
                )
            entry = ResourceTemplate(
                uri_template=uri,
                name=name,
                title=title,
                description=description,
                mime_type=mime_type,
                icons=icons,
                meta=meta,
            )
            self._templates[uri] = _TemplateEntry(entry, template, signature)
        else:
            if any(p.default is p.empty for p in signature.params):
                raise TypeError(f"resource {name!r}: a static resource takes no arguments")
            entry = Resource(
                uri=uri,
                name=name,
                title=title,
                description=description,
                mime_type=mime_type,
                size=size,
                icons=icons,
                meta=meta,
            )
            self._resources[uri] = _ResourceEntry(entry, signature)
        self.notify_resources_changed()
        return entry

    def remove_resource(self, uri: str) -> None:
        """Remove a resource or template by URI (template). Raises :class:`KeyError`."""
        if self._resources.pop(uri, None) is None:
            del self._templates[uri]
        self.notify_resources_changed()

    @overload
    def prompt[F: Callable[..., Any]](self, fn: F, /) -> F: ...
    @overload
    def prompt[F: Callable[..., Any]](
        self,
        fn: None = None,
        /,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
    ) -> Callable[[F], F]: ...
    def prompt[F: Callable[..., Any]](
        self,
        fn: F | None = None,
        /,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
    ) -> F | Callable[[F], F]:
        """Register a function as a prompt template.

        Parameters become prompt arguments (required unless they have a default).
        The function returns ``str`` (a user message), a
        :class:`~mcpico.types.PromptMessage`, a list of either, or a
        :class:`~mcpico.types.GetPromptResult`.
        """

        def register(fn: F) -> F:
            self.add_prompt(
                fn, name=name, title=title, description=description, icons=icons, meta=meta
            )
            return fn

        return register if fn is None else register(fn)

    def add_prompt(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        icons: list[Icon] | None = None,
        meta: JSONObject | None = None,
    ) -> Prompt:
        """Register a prompt, replacing any of the same name. See :meth:`prompt`."""
        name = _name_of(fn, name)
        signature = inspect_function(fn, name=name)
        arguments = [
            PromptArgument(name=p.name, required=p.default is p.empty or None)
            for p in signature.params
        ]
        prompt = Prompt(
            name=name,
            title=title,
            description=description if description is not None else description_of(fn),
            arguments=arguments or None,
            icons=icons,
            meta=meta,
        )
        self._prompts[name] = _PromptEntry(prompt, signature)
        self.notify_prompts_changed()
        return prompt

    def remove_prompt(self, name: str) -> None:
        """Remove a prompt. Raises :class:`KeyError` if it does not exist."""
        del self._prompts[name]
        self.notify_prompts_changed()

    def completion[F: CompletionHandler](self, fn: F) -> F:
        """Register the argument-completion handler.

        It is called as ``fn(ref, argument_name, partial_value, other_arguments)`` and
        returns candidate values, or a :class:`~mcpico.types.Completion`.
        """
        self._completion = fn
        return fn

    def get_tool(self, name: str) -> Tool | None:
        """The registered tool called ``name``, or ``None``."""
        entry = self._tools.get(name)
        return entry.tool if entry else None

    def header_params(self, tool: str) -> tuple[HeaderParam, ...]:
        """The ``x-mcp-header`` annotated parameters of a tool."""
        entry = self._tools.get(tool)
        return entry.headers if entry else ()

    # --- Change notifications -----------------------------------------------------------

    def notify_tools_changed(self) -> None:
        """Tell subscribed clients that the list of tools changed."""
        self._emit("notifications/tools/list_changed", {}, lambda f: bool(f.tools_list_changed))

    def notify_prompts_changed(self) -> None:
        """Tell subscribed clients that the list of prompts changed."""
        self._emit("notifications/prompts/list_changed", {}, lambda f: bool(f.prompts_list_changed))

    def notify_resources_changed(self) -> None:
        """Tell subscribed clients that the list of resources changed."""
        self._emit(
            "notifications/resources/list_changed", {}, lambda f: bool(f.resources_list_changed)
        )

    def notify_resource_updated(self, uri: str) -> None:
        """Tell subscribed clients that the resource at ``uri`` changed."""
        self._emit(
            "notifications/resources/updated",
            {"uri": uri},
            lambda f: uri in (f.resource_subscriptions or ()),
        )

    def _emit(
        self, method: str, params: JSONObject, wanted: Callable[[SubscriptionFilter], bool]
    ) -> None:
        for listener in self._listeners:
            if wanted(listener.filter):
                listener.queue.put_nowait((method, params))

    def close(self) -> None:
        """End all open ``subscriptions/listen`` streams gracefully."""
        for listener in self._listeners:
            listener.queue.put_nowait(None)

    # --- Capabilities -------------------------------------------------------------------

    @property
    def capabilities(self) -> ServerCapabilities:
        """What the server offers, given what is registered."""
        has_resources = bool(self._resources or self._templates)
        return ServerCapabilities(
            tools=ToolsCapability(list_changed=True) if self._tools else None,
            resources=ResourcesCapability(subscribe=True, list_changed=True)
            if has_resources
            else None,
            prompts=PromptsCapability(list_changed=True) if self._prompts else None,
            completions={} if self._completion else None,
        )

    @property
    def _stateless_versions(self) -> tuple[str, ...]:
        """The served revisions that use per-request metadata instead of ``initialize``."""
        return tuple(v for v in self.protocol_versions if v in SUPPORTED_PROTOCOL_VERSIONS)

    def _supports(self, method: str) -> bool:
        caps = self.capabilities
        group = method.split("/", 1)[0]
        return {
            "server": True,
            "subscriptions": True,
            "tools": caps.tools is not None,
            "resources": caps.resources is not None,
            "prompts": caps.prompts is not None,
            "completion": caps.completions is not None,
        }.get(group, False) and (method in self._handlers or method == "subscriptions/listen")

    # --- Request handling ---------------------------------------------------------------

    async def handle(
        self,
        request: jsonrpc.Request,
        send: SendNotification,
        *,
        access_token: AccessToken | None = None,
    ) -> jsonrpc.Response:
        """Validate and process one request. ``send`` delivers request-scoped notifications."""
        error = self.validate(request)
        if error is not None:
            return jsonrpc.Response(request.id, error=error)
        return await self.dispatch(request, send, access_token=access_token)

    def validate(self, request: jsonrpc.Request) -> MCPError | None:
        """Check protocol version, request metadata and method before processing.

        Errors returned here map to HTTP ``400`` (``404`` for unknown methods).
        """
        meta = jsonrpc.as_object(request.params.get("_meta"))
        if request.method == "initialize" and (meta is None or META_PROTOCOL_VERSION not in meta):
            # A legacy handshake: name the versions so the client can switch.
            requested = request.params.get("protocolVersion")
            return UnsupportedVersionError(
                "This server does not serve initialize-based protocol versions; supported: "
                + ", ".join(self.protocol_versions),
                {"supported": list(self.protocol_versions), "requested": str(requested)},
            )
        if meta is None:
            return MCPError(INVALID_PARAMS, "Invalid params: missing '_meta'")
        version = meta.get(META_PROTOCOL_VERSION)
        if not isinstance(version, str):
            return MCPError(
                INVALID_PARAMS, f"Invalid params: missing '_meta.{META_PROTOCOL_VERSION}'"
            )
        if version not in self._stateless_versions:
            # Versions usable in request metadata; else the initialize-based ones.
            supported = self._stateless_versions or self.protocol_versions
            return UnsupportedVersionError(
                "Unsupported protocol version",
                {"supported": list(supported), "requested": version},
            )
        if jsonrpc.as_object(meta.get(META_CLIENT_CAPABILITIES)) is None:
            return MCPError(
                INVALID_PARAMS, f"Invalid params: missing '_meta.{META_CLIENT_CAPABILITIES}'"
            )
        if not self._supports(request.method):
            return MCPError(METHOD_NOT_FOUND, f"Method not found: {request.method}")
        return None

    async def dispatch(
        self,
        request: jsonrpc.Request,
        send: SendNotification,
        *,
        access_token: AccessToken | None = None,
    ) -> jsonrpc.Response:
        """Process a request that passed :meth:`validate`."""
        params = request.params
        meta: JSONObject = params["_meta"]
        try:
            capabilities = msgspec.convert(meta[META_CLIENT_CAPABILITIES], ClientCapabilities)
            info = meta.get(META_CLIENT_INFO)
            client_info = None if info is None else msgspec.convert(info, Implementation)
            responses = self._input_responses(request, access_token)
        except (msgspec.ValidationError, ValueError) as exc:
            return jsonrpc.Response(request.id, error=_bad_params(exc))
        except MCPError as exc:
            return jsonrpc.Response(request.id, error=exc)
        ctx = Context(
            request_id=request.id,
            method=request.method,
            meta=meta,
            protocol_version=meta[META_PROTOCOL_VERSION],
            client_capabilities=capabilities,
            client_info=client_info,
            access_token=access_token,
            input_responses=responses,
            send=send,
        )
        try:
            if request.method == "subscriptions/listen":
                return await self._listen(request, send)
            result = await self._handlers[request.method](ctx, params)
            if isinstance(result, InputRequiredResult) and request.method not in INPUT_METHODS:
                raise TypeError(f"{request.method} cannot ask for input")
        except InputRequired as exc:
            principal = access_token.principal if access_token else None
            state = self._signer.dump(request.method, params, principal, responses)
            result = InputRequiredResult(input_requests=exc.requests, request_state=state)
        except MCPError as exc:
            return jsonrpc.Response(request.id, error=exc)
        except msgspec.ValidationError as exc:
            return jsonrpc.Response(request.id, error=_bad_params(exc))
        except (InsufficientScopeError, asyncio.CancelledError):
            raise
        except Exception:
            logger.exception("error handling %s", request.method)
            return jsonrpc.Response(request.id, error=MCPError(INTERNAL_ERROR, "Internal error"))
        finally:
            ctx._done = True  # pyright: ignore[reportPrivateUsage]
        return jsonrpc.Response(request.id, result=self._finish(result))

    def _input_responses(self, request: jsonrpc.Request, token: AccessToken | None) -> JSONObject:
        """Collect input responses from a verified ``requestState`` and ``inputResponses``."""
        if request.method not in INPUT_METHODS:
            return {}
        params = request.params
        responses: JSONObject = {}
        state = params.get("requestState")
        if state is not None:
            if not isinstance(state, str):
                raise ValueError("'requestState' must be a string")
            principal = token.principal if token else None
            responses.update(self._signer.load(state, request.method, params, principal))
        received = jsonrpc.as_object(params.get("inputResponses", {}))
        if received is None or not all(jsonrpc.as_object(v) is not None for v in received.values()):
            raise ValueError("'inputResponses' must map keys to response objects")
        responses.update(received)
        return responses

    def _finish(self, result: msgspec.Struct) -> JSONObject:
        out: JSONObject = msgspec.to_builtins(result)
        out["resultType"] = getattr(result, "result_type", "complete")
        if hasattr(result, "ttl_ms") and out["resultType"] == "complete":
            out.setdefault("ttlMs", self.ttl_ms)
            out.setdefault("cacheScope", self.cache_scope)
        out.setdefault("_meta", {}).setdefault(META_SERVER_INFO, msgspec.to_builtins(self.info))
        return out

    def _page[T](self, items: list[T], params: JSONObject) -> tuple[list[T], str | None]:
        cursor = params.get("cursor")
        start = 0
        if cursor is not None:
            try:
                start = int(base64.urlsafe_b64decode(cursor).decode())
                if start < 0:
                    raise ValueError
            except (TypeError, ValueError):  # includes binascii.Error and UnicodeDecodeError
                raise MCPError(INVALID_PARAMS, "Invalid params: invalid cursor") from None
        if self.page_size is None:
            return (items if start == 0 else items[start:]), None
        end = start + self.page_size
        next_cursor = (
            base64.urlsafe_b64encode(str(end).encode()).decode() if end < len(items) else None
        )
        return items[start:end], next_cursor

    # --- Method handlers ----------------------------------------------------------------

    async def _discover(self, ctx: Context, params: JSONObject) -> DiscoverResult:
        return DiscoverResult(
            supported_versions=list(self._stateless_versions),
            capabilities=self.capabilities,
            instructions=self.instructions,
        )

    async def _list_tools(self, ctx: Context, params: JSONObject) -> ListToolsResult:
        tools, cursor = self._page([e.tool for e in self._tools.values()], params)
        return ListToolsResult(tools=tools, next_cursor=cursor)

    async def _call_tool(
        self, ctx: Context, params: JSONObject
    ) -> CallToolResult | InputRequiredResult:
        name = params.get("name")
        entry = self._tools.get(name) if isinstance(name, str) else None
        if entry is None:
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {name}")
        arguments = _object(params, "arguments")
        try:
            if entry.validator is not None:
                if errors := entry.validator.errors(arguments):
                    return _tool_error(f"Invalid arguments: {'; '.join(errors)}")
            else:
                arguments = entry.signature.convert(arguments)
        except msgspec.ValidationError as exc:
            return _tool_error(f"Invalid arguments: {exc}")
        try:
            value = await entry.signature.call(arguments, ctx)
        except (MCPError, InputRequired, InsufficientScopeError, asyncio.CancelledError):
            raise
        except Exception as exc:
            logger.info("tool %r failed", entry.tool.name, exc_info=True)
            return _tool_error(str(exc) or type(exc).__name__)
        return self._tool_result(entry, value)

    def _tool_result(self, entry: _ToolEntry, value: Any) -> CallToolResult | InputRequiredResult:
        if isinstance(value, CallToolResult | InputRequiredResult):
            return value
        if not entry.structured and (
            isinstance(value, (str, list)) or value is None or _is_content(value)
        ):
            return CallToolResult(content=_content(value))
        structured = msgspec.to_builtins(value)
        if entry.output_validator is not None and (
            errors := entry.output_validator.errors(structured)
        ):
            raise MCPError(
                INTERNAL_ERROR, f"Tool output does not match its schema: {'; '.join(errors)}"
            )
        text = msgspec.json.encode(structured).decode()
        return CallToolResult(content=[TextContent(text=text)], structured_content=structured)

    async def _list_resources(self, ctx: Context, params: JSONObject) -> ListResourcesResult:
        resources, cursor = self._page([e.resource for e in self._resources.values()], params)
        return ListResourcesResult(resources=resources, next_cursor=cursor)

    async def _list_resource_templates(
        self, ctx: Context, params: JSONObject
    ) -> ListResourceTemplatesResult:
        templates, cursor = self._page([e.template for e in self._templates.values()], params)
        return ListResourceTemplatesResult(resource_templates=templates, next_cursor=cursor)

    async def _read_resource(
        self, ctx: Context, params: JSONObject
    ) -> ReadResourceResult | InputRequiredResult:
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise MCPError(INVALID_PARAMS, "Invalid params: 'uri' must be a string")
        arguments: JSONObject = {}
        if (static := self._resources.get(uri)) is not None:
            signature, mime_type = static.signature, static.resource.mime_type
        else:
            for entry in self._templates.values():
                if (variables := entry.uri_template.match(uri)) is not None:
                    signature, mime_type = entry.signature, entry.template.mime_type
                    arguments = signature.convert(variables, strict=False)
                    break
            else:
                raise MCPError(INVALID_PARAMS, f"Resource not found: {uri}", {"uri": uri})
        value = await signature.call(arguments, ctx)
        if isinstance(value, ReadResourceResult | InputRequiredResult):
            return value
        return ReadResourceResult(contents=_resource_contents(uri, mime_type, value))

    async def _list_prompts(self, ctx: Context, params: JSONObject) -> ListPromptsResult:
        prompts, cursor = self._page([e.prompt for e in self._prompts.values()], params)
        return ListPromptsResult(prompts=prompts, next_cursor=cursor)

    async def _get_prompt(
        self, ctx: Context, params: JSONObject
    ) -> GetPromptResult | InputRequiredResult:
        name = params.get("name")
        entry = self._prompts.get(name) if isinstance(name, str) else None
        if entry is None:
            raise MCPError(INVALID_PARAMS, f"Unknown prompt: {name}")
        arguments = _object(params, "arguments")
        value = await entry.signature.call(entry.signature.convert(arguments, strict=False), ctx)
        if isinstance(value, GetPromptResult | InputRequiredResult):
            return value
        items = _items(value)
        messages = [
            m
            if isinstance(m, PromptMessage)
            else PromptMessage(role="user", content=_content(m)[0])
            for m in items
        ]
        return GetPromptResult(messages=messages, description=entry.prompt.description)

    async def _complete(self, ctx: Context, params: JSONObject) -> CompleteResult:
        assert self._completion is not None
        ref = msgspec.convert(params.get("ref"), PromptReference | ResourceTemplateReference)
        argument = jsonrpc.as_object(params.get("argument"))
        if (
            argument is None
            or not isinstance(name := argument.get("name"), str)
            or not isinstance(partial := argument.get("value"), str)
        ):
            raise MCPError(INVALID_PARAMS, "Invalid params: 'argument' needs 'name' and 'value'")
        other = msgspec.convert(_object(_object(params, "context"), "arguments"), dict[str, str])
        value = self._completion(ref, name, partial, other)
        if not isinstance(value, (list, Completion)):
            value = await value
        if isinstance(value, list):
            value = Completion(
                values=value[:MAX_COMPLETION_VALUES],
                total=len(value),
                has_more=len(value) > MAX_COMPLETION_VALUES,
            )
        return CompleteResult(completion=value)

    async def _listen(self, request: jsonrpc.Request, send: SendNotification) -> jsonrpc.Response:
        try:
            requested = msgspec.convert(
                _object(request.params, "notifications"), SubscriptionFilter
            )
        except msgspec.ValidationError as exc:
            return jsonrpc.Response(request.id, error=_bad_params(exc))
        caps = self.capabilities
        accepted = SubscriptionFilter(
            tools_list_changed=(requested.tools_list_changed and caps.tools is not None) or None,
            prompts_list_changed=(requested.prompts_list_changed and caps.prompts is not None)
            or None,
            resources_list_changed=(requested.resources_list_changed and caps.resources is not None)
            or None,
            resource_subscriptions=requested.resource_subscriptions if caps.resources else None,
        )
        tag = {META_SUBSCRIPTION_ID: request.id}
        listener = _Listener(accepted, asyncio.Queue())
        self._listeners.add(listener)
        try:
            await send(
                "notifications/subscriptions/acknowledged",
                {"_meta": tag, "notifications": msgspec.to_builtins(accepted)},
            )
            while (item := await listener.queue.get()) is not None:
                method, params = item
                await send(method, {**params, "_meta": tag})
            await send("notifications/cancelled", {"requestId": request.id, "_meta": tag})
        finally:
            self._listeners.discard(listener)
        result: JSONObject = {
            "resultType": "complete",
            "_meta": {**tag, META_SERVER_INFO: msgspec.to_builtins(self.info)},
        }
        return jsonrpc.Response(request.id, result=result)

    # --- Running ------------------------------------------------------------------------

    @overload
    def run(self, transport: Literal["stdio"] = "stdio") -> None: ...
    @overload
    def run(self, transport: Literal["http"], **options: Unpack[HttpOptions]) -> None: ...
    def run(
        self, transport: Literal["stdio", "http"] = "stdio", **options: Unpack[HttpOptions]
    ) -> None:
        """Serve until interrupted, over stdio or Streamable HTTP.

        HTTP options (``host``, ``port``, ``auth``, ...) are those of
        :func:`mcpico.http.serve_async`.
        """
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(self._serve(transport, options))

    @overload
    async def serve(self, transport: Literal["stdio"] = "stdio") -> None: ...
    @overload
    async def serve(self, transport: Literal["http"], **options: Unpack[HttpOptions]) -> None: ...
    async def serve(
        self, transport: Literal["stdio", "http"] = "stdio", **options: Unpack[HttpOptions]
    ) -> None:
        """Serve until cancelled, over stdio or Streamable HTTP. See :meth:`run`."""
        await self._serve(transport, options)

    async def _serve(self, transport: str, options: HttpOptions) -> None:
        if transport == "stdio":
            if options:
                raise TypeError(f"unexpected options for stdio: {sorted(options)}")
            from .stdio import serve_stdio

            await serve_stdio(self)
        elif transport == "http":
            from .http import serve_async

            arguments: dict[str, Any] = {**options}
            await serve_async(self, **arguments)
        else:
            raise ValueError(f"transport must be 'stdio' or 'http', not {transport!r}")


def _object(params: JSONObject, key: str) -> JSONObject:
    """The optional object at ``key``, empty when absent."""
    value = params.get(key)
    obj = jsonrpc.as_object({} if value is None else value)
    if obj is None:
        raise MCPError(INVALID_PARAMS, f"Invalid params: {key!r} must be an object")
    return obj


def _name_of(fn: Callable[..., Any], name: str | None) -> str:
    """The registered name: ``name``, or the function's own name."""
    if name is None:
        own: object = getattr(fn, "__name__", None)
        if not isinstance(own, str):
            raise TypeError(f"pass name= to register {fn!r}, which has no __name__")
        name = own
    if not name:
        raise ValueError("name must not be empty")
    return name


def _items(value: object) -> list[object]:
    items = jsonrpc.as_list(value)
    return [value] if items is None else items


def _is_content(value: object) -> TypeIs[ContentBlock]:
    return isinstance(
        value, TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource
    )


def _content(value: Any) -> list[ContentBlock]:
    if value is None:
        return []
    items = _items(value)
    out: list[ContentBlock] = []
    for item in items:
        if isinstance(item, str):
            out.append(TextContent(text=item))
        elif _is_content(item):
            out.append(item)
        else:
            out.append(TextContent(text=msgspec.json.encode(item).decode()))
    return out


def _tool_error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(text=message)], is_error=True)


def _resource_contents(uri: str, mime_type: str | None, value: Any) -> list[ResourceContents]:
    items = _items(value)
    out: list[ResourceContents] = []
    for item in items:
        if isinstance(item, ResourceContents):
            out.append(item)
        elif isinstance(item, bytes | bytearray):
            blob = base64.b64encode(item).decode("ascii")
            out.append(ResourceContents(uri=uri, blob=blob, mime_type=mime_type))
        elif isinstance(item, str):
            out.append(ResourceContents(uri=uri, text=item, mime_type=mime_type))
        else:
            raise TypeError(f"resource handler returned unsupported {type(item).__name__}")
    return out
