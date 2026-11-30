"""Model Context Protocol data types (revision 2026-07-28).

Every type is an immutable :class:`msgspec.Struct`. Python attribute names are
``snake_case``; on the wire they are ``camelCase`` as defined by the
specification. ``_meta`` is exposed as ``meta``.
"""

from __future__ import annotations

import base64
from typing import Any, Literal, Self

import msgspec

from .errors import ToolError
from .jsonrpc import JSONObject

__all__ = [
    "LATEST_PROTOCOL_VERSION",
    "LEGACY_PROTOCOL_VERSIONS",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "Annotations",
    "AudioContent",
    "CacheScope",
    "CallToolResult",
    "ClientCapabilities",
    "CompleteResult",
    "Completion",
    "ContentBlock",
    "DiscoverResult",
    "ElicitRequest",
    "ElicitResult",
    "ElicitValue",
    "ElicitationCapability",
    "EmbeddedResource",
    "GetPromptResult",
    "Icon",
    "ImageContent",
    "Implementation",
    "InputRequest",
    "InputRequiredResult",
    "JSONObject",
    "ListPromptsResult",
    "ListResourceTemplatesResult",
    "ListResourcesResult",
    "ListToolsResult",
    "Notification",
    "Prompt",
    "PromptArgument",
    "PromptMessage",
    "PromptReference",
    "PromptsCapability",
    "ReadResourceResult",
    "Resource",
    "ResourceContents",
    "ResourceLink",
    "ResourceTemplate",
    "ResourceTemplateReference",
    "ResourcesCapability",
    "Role",
    "ServerCapabilities",
    "SubscriptionFilter",
    "TextContent",
    "Tool",
    "ToolAnnotations",
    "ToolsCapability",
]

LATEST_PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (LATEST_PROTOCOL_VERSION,)
#: Initialize-based revisions, served by the legacy layer (``mcpico._legacy``).
LEGACY_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-11-25",)

type Role = Literal["user", "assistant"]
type CacheScope = Literal["public", "private"]


class _Model(msgspec.Struct, kw_only=True, omit_defaults=True, rename="camel", frozen=True):
    """Base for all protocol types."""


# --- Identity and capabilities -------------------------------------------------------------


class Icon(_Model, kw_only=True, frozen=True):
    src: str
    mime_type: str | None = None
    sizes: list[str] | None = None
    theme: Literal["light", "dark"] | None = None


class Implementation(_Model, kw_only=True, frozen=True):
    """Name and version of an MCP client or server implementation."""

    name: str
    version: str
    title: str | None = None
    description: str | None = None
    website_url: str | None = None
    icons: list[Icon] | None = None


class ElicitationCapability(_Model, kw_only=True, frozen=True):
    form: JSONObject | None = None
    url: JSONObject | None = None


class ClientCapabilities(_Model, kw_only=True, frozen=True):
    elicitation: ElicitationCapability | None = None
    experimental: dict[str, JSONObject] | None = None
    extensions: dict[str, JSONObject] | None = None


class PromptsCapability(_Model, kw_only=True, frozen=True):
    list_changed: bool | None = None


class ResourcesCapability(_Model, kw_only=True, frozen=True):
    subscribe: bool | None = None
    list_changed: bool | None = None


class ToolsCapability(_Model, kw_only=True, frozen=True):
    list_changed: bool | None = None


class ServerCapabilities(_Model, kw_only=True, frozen=True):
    completions: JSONObject | None = None
    prompts: PromptsCapability | None = None
    resources: ResourcesCapability | None = None
    tools: ToolsCapability | None = None
    experimental: dict[str, JSONObject] | None = None
    extensions: dict[str, JSONObject] | None = None


# --- Content ---------------------------------------------------------------------------------


class Annotations(_Model, kw_only=True, frozen=True):
    audience: list[Role] | None = None
    priority: float | None = None
    last_modified: str | None = None


class ResourceContents(_Model, kw_only=True, frozen=True):
    """Contents of a resource: exactly one of ``text`` or ``blob`` (base64) is set."""

    uri: str
    text: str | None = None
    blob: str | None = None
    mime_type: str | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")

    def __post_init__(self) -> None:
        if (self.text is None) == (self.blob is None):
            raise ValueError("exactly one of 'text' or 'blob' must be set")


class _Content(_Model, tag_field="type", kw_only=True, frozen=True):
    pass


class TextContent(_Content, tag="text", kw_only=True, frozen=True):
    text: str
    annotations: Annotations | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class ImageContent(_Content, tag="image", kw_only=True, frozen=True):
    data: str
    mime_type: str
    annotations: Annotations | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class AudioContent(_Content, tag="audio", kw_only=True, frozen=True):
    data: str
    mime_type: str
    annotations: Annotations | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class ResourceLink(_Content, tag="resource_link", kw_only=True, frozen=True):
    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None
    icons: list[Icon] | None = None
    annotations: Annotations | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class EmbeddedResource(_Content, tag="resource", kw_only=True, frozen=True):
    resource: ResourceContents
    annotations: Annotations | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


type ContentBlock = TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource


# --- Results ---------------------------------------------------------------------------------


class _Result(_Model, kw_only=True, frozen=True):
    result_type: str = "complete"
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class _CacheableResult(_Result, kw_only=True, frozen=True):
    # Filled in from server defaults when left unset.
    ttl_ms: int | None = None
    cache_scope: CacheScope | None = None


class ElicitRequest(_Model, kw_only=True, frozen=True):
    """A request for user input, carried inside an :class:`InputRequiredResult`.

    ``mode="form"`` requires ``requested_schema``; ``mode="url"`` requires ``url``.
    """

    message: str
    mode: Literal["form", "url"] = "form"
    requested_schema: JSONObject | None = None
    url: str | None = None

    def __post_init__(self) -> None:
        if self.mode == "form" and self.requested_schema is None:
            raise ValueError("form mode elicitation requires 'requested_schema'")
        if self.mode == "url" and self.url is None:
            raise ValueError("url mode elicitation requires 'url'")


type ElicitValue = str | int | float | bool | list[str]


class ElicitResult(_Model, kw_only=True, frozen=True):
    action: Literal["accept", "decline", "cancel"]
    content: dict[str, ElicitValue] | None = None


class InputRequest(_Model, kw_only=True, frozen=True):
    """A server-to-client request embedded in an :class:`InputRequiredResult`."""

    method: str
    params: JSONObject = msgspec.field(default_factory=dict[str, Any])

    @classmethod
    def elicit(cls, request: ElicitRequest) -> Self:
        return cls(method="elicitation/create", params=msgspec.to_builtins(request))


class InputRequiredResult(_Result, kw_only=True, frozen=True):
    """Interim result asking the client to retry the request with additional input."""

    result_type: str = "input_required"
    input_requests: dict[str, InputRequest] | None = None
    request_state: str | None = None

    def __post_init__(self) -> None:
        if (self.input_requests is None or len(self.input_requests) == 0) and (
            self.request_state is None
        ):
            raise ValueError("needs at least one of 'input_requests' or 'request_state'")


class DiscoverResult(_CacheableResult, kw_only=True, frozen=True):
    supported_versions: list[str]
    capabilities: ServerCapabilities
    instructions: str | None = None


class ToolAnnotations(_Model, kw_only=True, frozen=True):
    title: str | None = None
    read_only_hint: bool | None = None
    destructive_hint: bool | None = None
    idempotent_hint: bool | None = None
    open_world_hint: bool | None = None


class Tool(_Model, kw_only=True, frozen=True):
    name: str
    input_schema: JSONObject
    title: str | None = None
    description: str | None = None
    output_schema: JSONObject | None = None
    annotations: ToolAnnotations | None = None
    icons: list[Icon] | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class ListToolsResult(_CacheableResult, kw_only=True, frozen=True):
    tools: list[Tool]
    next_cursor: str | None = None


class CallToolResult(_Result, kw_only=True, frozen=True):
    content: list[ContentBlock] = msgspec.field(default_factory=list[ContentBlock])
    structured_content: Any = None
    is_error: bool = False

    @property
    def text(self) -> str:
        """The text of all text content blocks, joined by newlines."""
        return "\n".join(block.text for block in self.content if isinstance(block, TextContent))

    def parse[T](self, cls: type[T], /) -> T:
        """The structured content as an instance of ``cls``.

        Raises:
            ToolError: The tool failed.
            msgspec.ValidationError: The structured content does not match ``cls``.
        """
        if self.is_error:
            raise ToolError(self)
        return msgspec.convert(self.structured_content, cls)


class Resource(_Model, kw_only=True, frozen=True):
    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None
    annotations: Annotations | None = None
    icons: list[Icon] | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class ResourceTemplate(_Model, kw_only=True, frozen=True):
    uri_template: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    annotations: Annotations | None = None
    icons: list[Icon] | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class ListResourcesResult(_CacheableResult, kw_only=True, frozen=True):
    resources: list[Resource]
    next_cursor: str | None = None


class ListResourceTemplatesResult(_CacheableResult, kw_only=True, frozen=True):
    resource_templates: list[ResourceTemplate]
    next_cursor: str | None = None


class ReadResourceResult(_CacheableResult, kw_only=True, frozen=True):
    contents: list[ResourceContents]

    @property
    def text(self) -> str:
        """The text of all text contents, joined by newlines."""
        return "\n".join(c.text for c in self.contents if c.text is not None)

    @property
    def data(self) -> bytes:
        """The decoded bytes of all blob contents, concatenated."""
        return b"".join(base64.b64decode(c.blob) for c in self.contents if c.blob is not None)


class PromptArgument(_Model, kw_only=True, frozen=True):
    name: str
    title: str | None = None
    description: str | None = None
    required: bool | None = None


class Prompt(_Model, kw_only=True, frozen=True):
    name: str
    title: str | None = None
    description: str | None = None
    arguments: list[PromptArgument] | None = None
    icons: list[Icon] | None = None
    meta: JSONObject | None = msgspec.field(default=None, name="_meta")


class PromptMessage(_Model, kw_only=True, frozen=True):
    role: Role
    content: ContentBlock


class ListPromptsResult(_CacheableResult, kw_only=True, frozen=True):
    prompts: list[Prompt]
    next_cursor: str | None = None


class GetPromptResult(_Result, kw_only=True, frozen=True):
    messages: list[PromptMessage]
    description: str | None = None


class _Reference(_Model, tag_field="type", kw_only=True, frozen=True):
    pass


class PromptReference(_Reference, tag="ref/prompt", kw_only=True, frozen=True):
    name: str
    title: str | None = None


class ResourceTemplateReference(_Reference, tag="ref/resource", kw_only=True, frozen=True):
    uri: str


class Completion(_Model, kw_only=True, frozen=True):
    values: list[str]
    total: int | None = None
    has_more: bool | None = None


class CompleteResult(_Result, kw_only=True, frozen=True):
    completion: Completion


class SubscriptionFilter(_Model, kw_only=True, frozen=True):
    """Notification types a client opts in to with ``subscriptions/listen``."""

    tools_list_changed: bool | None = None
    prompts_list_changed: bool | None = None
    resources_list_changed: bool | None = None
    resource_subscriptions: list[str] | None = None


class Notification(_Model, kw_only=True, frozen=True):
    """A server-to-client notification."""

    method: str
    params: JSONObject = msgspec.field(default_factory=dict[str, Any])
