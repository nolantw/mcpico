"""Server and client behaviour, end to end over the in-memory transport."""

from __future__ import annotations

import asyncio
import functools
import gc
import sys
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Annotated, Any, override

import httpx2
import msgspec
import pytest

from mcpico import Client, Context, MCPError, MemoryTransport, Server, jsonrpc
from mcpico.errors import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    MissingCapabilityError,
    ProtocolViolationError,
    ToolError,
    UnsupportedVersionError,
)
from mcpico.http import HttpTransport, create_app
from mcpico.types import (
    LATEST_PROTOCOL_VERSION,
    CallToolResult,
    ElicitRequest,
    ElicitResult,
    ElicitValue,
    JSONObject,
    PromptReference,
    ResourceTemplateReference,
    TextContent,
)


class Weather(msgspec.Struct):
    city: str
    celsius: float


class Age(msgspec.Struct):
    age: int
    note: str | None = None


class Address(msgspec.Struct):
    home: Weather


def make_server() -> Server:
    server = Server("demo", "1.0", instructions="Be nice.", ttl_ms=1000, page_size=2)

    @server.tool
    def add(a: int, b: int = 2) -> int:
        """Add two numbers."""
        return a + b

    @server.tool
    async def weather(
        city: Annotated[str, msgspec.Meta(description="City")], ctx: Context
    ) -> Weather:
        await ctx.report_progress(1, 2, "halfway")
        return Weather(city, 20.5)

    @server.tool
    def fail() -> str:
        raise RuntimeError("boom")

    @server.tool
    def greet(ctx: Context) -> str:
        name = ctx.elicit("Name?", {"type": "object", "properties": {"name": {"type": "string"}}})
        age = ctx.elicit("Age?", Age)
        assert name.content is not None
        return f"{name.content['name']} is {age.age}" if age else "declined"

    @server.tool
    def nested(ctx: Context) -> str:
        return str(ctx.elicit("Where?", Address))

    @server.resource("file:///hello.txt", mime_type="text/plain")
    def hello() -> str:
        return "hi"

    @server.resource("users://{uid}/avatar")
    def avatar(uid: int) -> bytes:
        return f"avatar {uid}".encode()

    @server.prompt
    def review(code: str, language: str = "python") -> str:
        """Review some code."""
        return f"Review this {language}: {code}"

    @server.completion
    def complete(
        ref: PromptReference | ResourceTemplateReference,
        argument: str,
        value: str,
        context: dict[str, str],
    ) -> list[str]:
        return [x for x in ("python", "pyright", "rust") if x.startswith(value)]

    return server


@pytest.fixture
def server() -> Server:
    return make_server()


async def test_discover(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        result = await client.discover()
    assert result.supported_versions == [LATEST_PROTOCOL_VERSION]
    assert result.instructions == "Be nice."
    assert result.ttl_ms == 1000
    assert result.capabilities.tools is not None
    assert result.capabilities.prompts is not None
    assert result.capabilities.completions is not None


async def test_tools_schemas_and_paging(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        tools = {t.name: t for t in await client.list_tools()}  # spans several pages
    assert set(tools) == {"add", "weather", "fail", "greet", "nested"}
    add = tools["add"]
    assert add.description == "Add two numbers."
    assert add.input_schema["required"] == ["a"]
    assert add.input_schema["properties"]["b"]["default"] == 2
    assert tools["weather"].output_schema is not None
    assert "ctx" not in tools["weather"].input_schema["properties"]


async def test_call_tool(server: Server) -> None:
    progress: list[tuple[float, float | None, str | None]] = []
    async with Client(MemoryTransport(server)) as client:
        assert (await client.call_tool("add", {"a": 1})).structured_content == 3
        result = await client.call_tool(
            "weather", {"city": "Oslo"}, progress=lambda p, t, m: progress.append((p, t, m))
        )
        invalid = await client.call_tool("add", {"a": "x"})
        failed = await client.call_tool("fail")
    assert result.parse(Weather) == Weather("Oslo", 20.5)
    assert progress == [(1, 2, "halfway")]
    assert invalid.is_error is True
    assert failed.is_error is True
    assert "boom" in failed.text
    with pytest.raises(ToolError, match="boom") as info:
        failed.parse(str)
    assert info.value.result is failed


def test_result_text_joins_text_blocks() -> None:
    result = CallToolResult(content=[TextContent(text="a"), TextContent(text="b")])
    assert result.text == "a\nb"
    assert CallToolResult().text == ""


async def test_unknown_tool_is_an_error(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        with pytest.raises(MCPError) as info:
            await client.call_tool("nope")
    assert info.value.code == INVALID_PARAMS


async def test_multi_round_elicitation(server: Server) -> None:
    questions: list[str] = []
    answers: list[dict[str, ElicitValue]] = [{"name": "Ada"}, {"age": 36}]

    def answer(request: ElicitRequest) -> ElicitResult:
        questions.append(request.message)
        return ElicitResult(action="accept", content=answers.pop(0))

    async with Client(MemoryTransport(server), elicitation=answer) as client:
        result = await client.call_tool("greet")
    assert result.text == "Ada is 36"
    assert questions == ["Name?", "Age?"]


async def test_typed_elicitation(server: Server) -> None:
    requests: list[ElicitRequest] = []

    def answer(request: ElicitRequest) -> ElicitResult:
        requests.append(request)
        if request.message == "Name?":
            return ElicitResult(action="accept", content={"name": "Ada"})
        return ElicitResult(action="decline")

    async with Client(MemoryTransport(server), elicitation=answer) as client:
        declined = await client.call_tool("greet")
        nested = await client.call_tool("nested")
    assert declined.text == "declined"
    assert requests[1].requested_schema == {
        "type": "object",
        "properties": {"age": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["age"],
    }
    assert nested.is_error
    assert "forms are flat" in nested.text


async def test_elicitation_requires_capability(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        with pytest.raises(MissingCapabilityError):
            await client.call_tool("greet")


async def test_resources(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        [resource] = await client.list_resources()
        [template] = await client.list_resource_templates()
        static = await client.read_resource("file:///hello.txt")
        templated = await client.read_resource("users://7/avatar")
        with pytest.raises(MCPError) as info:
            await client.read_resource("users://x/missing")
    assert resource.uri == "file:///hello.txt"
    assert template.uri_template == "users://{uid}/avatar"
    assert static.text == "hi"
    assert templated.data == b"avatar 7"
    assert info.value.code == INVALID_PARAMS
    assert info.value.data == {"uri": "users://x/missing"}


async def test_prompts_and_completion(server: Server) -> None:
    async with Client(MemoryTransport(server)) as client:
        [prompt] = await client.list_prompts()
        result = await client.get_prompt("review", {"code": "x = 1"})
        completion = await client.complete(PromptReference(name="review"), "language", "py")
    assert prompt.arguments is not None
    assert [(a.name, a.required) for a in prompt.arguments] == [
        ("code", True),
        ("language", None),
    ]
    content = result.messages[0].content
    assert isinstance(content, TextContent)
    assert content.text == "Review this python: x = 1"
    assert completion.values == ["python", "pyright"]


async def test_listen(server: Server) -> None:
    async with (
        Client(MemoryTransport(server)) as client,
        client.listen(tools=True, prompts=True, resource_uris=["file:///hello.txt"]) as sub,
    ):
        assert sub.acknowledged.tools_list_changed is True
        server.notify_resource_updated("file:///hello.txt")
        server.notify_resource_updated("file:///other.txt")  # not subscribed
        server.remove_tool("fail")
        stream = aiter(sub)
        first, second = await anext(stream), await anext(stream)
        server.close()
        rest = [n async for n in stream]
    assert first.method == "notifications/resources/updated"
    assert first.params == {"uri": "file:///hello.txt"}
    assert second.method == "notifications/tools/list_changed"
    assert rest == []


async def test_cancellation_reaches_handler() -> None:
    server = Server("slow")
    cancelled = asyncio.Event()

    @server.tool
    async def slow() -> str:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    async with Client(MemoryTransport(server)) as client:
        with pytest.raises(TimeoutError):
            await client.call_tool("slow", timeout=0.1)
    async with asyncio.timeout(5):
        await cancelled.wait()


# --- Request validation ---------------------------------------------------------------


def request(method: str, meta: dict[str, Any] | None = None, **params: Any) -> jsonrpc.Request:
    default: JSONObject = {
        "io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return jsonrpc.Request(1, method, {**params, "_meta": default if meta is None else meta})


async def discard(method: str, params: JSONObject) -> None:
    pass


def test_validate(server: Server) -> None:
    assert server.validate(request("tools/list")) is None
    legacy = jsonrpc.Request(1, "initialize", {"protocolVersion": "2025-06-18"})
    assert isinstance(server.validate(legacy), UnsupportedVersionError)
    modern = server.validate(request("initialize"))
    assert modern is not None
    assert modern.code == METHOD_NOT_FOUND
    wrong = request(
        "tools/list",
        {
            "io.modelcontextprotocol/protocolVersion": "2025-06-18",
            "io.modelcontextprotocol/clientCapabilities": {},
        },
    )
    error = server.validate(wrong)
    assert isinstance(error, UnsupportedVersionError)
    assert error.requested == "2025-06-18"
    no_caps = request(
        "tools/list", {"io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION}
    )
    assert server.validate(no_caps) is not None
    unknown = server.validate(request("logging/setLevel"))
    assert unknown is not None
    assert unknown.code == METHOD_NOT_FOUND


async def test_results_carry_required_metadata(server: Server) -> None:
    response = await server.handle(request("tools/list"), discard)
    assert response.result is not None
    assert response.result["resultType"] == "complete"
    assert response.result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "demo"
    assert response.result["cacheScope"] == "private"


def test_registration(server: Server) -> None:
    replaced = server.add_tool(lambda: "x", name="add")
    assert server.get_tool("add") == replaced
    with pytest.raises(TypeError, match="uid"):
        server.add_resource(lambda other: "x", "users://{uid}/x")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]  # pyrefly: ignore[implicit-any-lambda]
    with pytest.raises(ValueError, match="x-mcp-header"):
        server.add_tool(
            lambda: "x",
            name="bad",
            input_schema={
                "type": "object",
                "properties": {"a": {"type": "object", "x-mcp-header": "A"}},
            },
        )


class RejectVersionOnce(MemoryTransport):
    """Rejects the first request's protocol version, advertising ``supported``."""

    def __init__(self, server: Server, supported: list[str]) -> None:
        super().__init__(server)
        self.supported = supported
        self.versions: list[str] = []

    @override
    @asynccontextmanager
    async def send(
        self, request: jsonrpc.Request, headers: Mapping[str, str]
    ) -> AsyncGenerator[AsyncIterator[Any]]:
        self.versions.append(request.params["_meta"]["io.modelcontextprotocol/protocolVersion"])
        if len(self.versions) == 1:
            data = {"supported": self.supported, "requested": self.versions[0]}
            error = UnsupportedVersionError("Unsupported protocol version", data)

            async def rejected() -> AsyncIterator[Any]:
                yield jsonrpc.Response(request.id, error=error)

            yield rejected()
            return
        async with super().send(request, headers) as stream:
            yield stream


async def test_client_retries_with_a_supported_version(server: Server) -> None:
    transport = RejectVersionOnce(server, ["1999-01-01", LATEST_PROTOCOL_VERSION])
    async with Client(transport, protocol_versions=[LATEST_PROTOCOL_VERSION]) as client:
        await client.list_tools()
    assert transport.versions[:2] == [LATEST_PROTOCOL_VERSION, LATEST_PROTOCOL_VERSION]


async def test_client_gives_up_without_a_common_version(server: Server) -> None:
    transport = RejectVersionOnce(server, ["1999-01-01"])
    async with Client(transport, protocol_versions=[LATEST_PROTOCOL_VERSION]) as client:
        with pytest.raises(UnsupportedVersionError):
            await client.list_tools()
    assert len(transport.versions) == 1


async def test_http_status_of_protocol_errors(server: Server) -> None:
    meta: JSONObject = {
        "io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
    }

    async def post(method: str, params: JSONObject, **extra: str) -> httpx2.Response:
        body: JSONObject = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params | {"_meta": meta},
        }
        return await http.post(
            "http://localhost/mcp", json=body, headers=headers | {"Mcp-Method": method} | extra
        )

    transport = httpx2.ASGITransport(app=create_app(server))
    async with httpx2.AsyncClient(transport=transport) as http:
        initialize = await post("initialize", {})
        missing = await post("tools/call", {"name": "greet"}, **{"Mcp-Name": "greet"})
    assert initialize.status_code == 404
    assert initialize.json()["error"]["code"] == METHOD_NOT_FOUND
    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == MISSING_REQUIRED_CLIENT_CAPABILITY


def test_registration_needs_a_name() -> None:
    server = Server("names")

    def greet(name: str) -> str:
        return f"hi {name}"

    with pytest.raises(TypeError, match="pass name="):
        server.add_tool(functools.partial(greet, "x"))
    with pytest.raises(ValueError, match="must not be empty"):
        server.add_tool(greet, name="")
    assert server.add_tool(functools.partial(greet, "x"), name="hi").name == "hi"


def test_run_rejects_unknown_transports_and_stdio_options() -> None:
    server = Server("run")
    run: Any = server.run  # what an unchecked caller can pass
    with pytest.raises(ValueError, match="transport must be"):
        run("sse")
    with pytest.raises(TypeError, match="unexpected options"):
        run(port=8000)


def test_version_error_ignores_malformed_data() -> None:
    error = MCPError.from_dict(
        {"code": -32022, "message": "no", "data": {"supported": None, "requested": 1}}
    )
    assert isinstance(error, UnsupportedVersionError)
    assert error.supported == []
    assert error.requested is None


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("tools/call", {"name": "add", "arguments": []}),
        ("prompts/get", {"name": "review", "arguments": ""}),
        ("subscriptions/listen", {"notifications": False}),
        ("tools/list", {"cursor": 1}),
        (
            "completion/complete",
            {"ref": {"type": "ref/prompt", "name": "review"}, "argument": {"name": "code"}},
        ),
    ],
)
async def test_malformed_params_are_rejected(
    server: Server, method: str, params: dict[str, Any]
) -> None:
    async with asyncio.timeout(5):
        response = await server.handle(request(method, **params), discard)
    assert response.error is not None
    assert response.error.code == INVALID_PARAMS


async def test_repeated_cursor_is_an_error() -> None:
    class Looping(Server):
        @override
        async def handle(
            self, request: jsonrpc.Request, send: Any, *, access_token: Any = None
        ) -> jsonrpc.Response:
            return jsonrpc.Response(request.id, result={"tools": [], "nextCursor": "same"})

    transport = MemoryTransport(Looping("looping"))
    async with Client(transport, protocol_versions=[LATEST_PROTOCOL_VERSION]) as client:
        with pytest.raises(ProtocolViolationError, match="repeated the cursor"):
            await client.list_tools()


def test_configuration_is_checked() -> None:
    with pytest.raises(ValueError, match="state_secret"):
        Server("s", state_secret=b"")
    with pytest.raises(ValueError, match="state_ttl"):
        Server("s", state_ttl=0)
    transport = MemoryTransport(Server("s"))
    with pytest.raises(ValueError, match="elicitation_modes"):
        Client(transport, elicitation_modes=())
    with pytest.raises(ValueError, match="timeout"):
        Client(transport, timeout=0)
    with pytest.raises(ValueError, match="max_input_rounds"):
        Client(transport, max_input_rounds=-1)


def test_uncallable_handlers_are_rejected() -> None:
    server = Server("s")

    def two_contexts(a: Context, b: Context) -> str:
        return ""

    def positional(a: int, /) -> str:
        return ""

    with pytest.raises(TypeError, match="one Context"):
        server.add_tool(two_contexts)
    with pytest.raises(TypeError, match="keyword parameter"):
        server.add_tool(positional, input_schema={"type": "object"})


def test_explicit_empty_description_is_kept() -> None:
    def documented() -> str:
        """From the docstring."""
        return ""

    assert Server("s").add_tool(documented, description="").description == ""


@pytest.mark.parametrize("http", [False, True])
def test_requests_leave_nothing_for_the_event_loop_to_clean_up(server: Server, http: bool) -> None:
    abandoned: list[str] = []

    async def use() -> None:
        hooks = sys.get_asyncgen_hooks()
        sys.set_asyncgen_hooks(finalizer=lambda gen: abandoned.append(repr(gen)))
        try:
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=create_app(server))
            ) as web:
                transport = (
                    HttpTransport("http://localhost/mcp", client=web)
                    if http
                    else MemoryTransport(server)
                )
                async with Client(transport) as client:
                    await client.call_tool("add", {"a": 1})
                    # Progress makes the HTTP response an event stream.
                    await client.call_tool(
                        "weather", {"city": "Oslo"}, progress=lambda p, t, m: None
                    )
            gc.collect()
        finally:
            sys.set_asyncgen_hooks(*hooks)

    asyncio.run(use())
    assert abandoned == []


def test_timed_out_request_leaves_no_task() -> None:
    server = Server("slow")

    @server.tool
    async def slow() -> str:
        await asyncio.sleep(60)
        return ""

    async def use() -> set[asyncio.Task[Any]]:
        async with Client(MemoryTransport(server)) as client:
            await client.discover()
            with pytest.raises(TimeoutError):
                await client.call_tool("slow", timeout=0.1)
        await asyncio.sleep(0)
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert asyncio.run(use()) == set()
