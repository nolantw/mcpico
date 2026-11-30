"""Integration tests against a real Granian server started through the public API."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from collections.abc import AsyncGenerator

import httpx2
import pytest

from mcpico import Client, Context, Server
from mcpico.errors import RequestTimeoutError
from mcpico.http import HttpTransport, serve_async
from mcpico.types import (
    LATEST_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSIONS,
    ElicitRequest,
    ElicitResult,
    JSONObject,
)

LEGACY = LEGACY_PROTOCOL_VERSIONS[0]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class App:
    def __init__(self, protocol_versions: tuple[str, ...] | None = None) -> None:
        self.server = Server("live", protocol_versions=protocol_versions)
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        server = self.server

        @server.tool
        def echo(text: str) -> str:
            return text

        @server.tool
        def ask(ctx: Context) -> str:
            schema: JSONObject = {"type": "object", "properties": {"name": {"type": "string"}}}
            answer = ctx.elicit("Name?", schema)
            return f"{(answer.content or {}).get('name')} via {ctx.protocol_version}"

        @server.tool
        async def count(n: int, ctx: Context) -> int:
            for i in range(1, n + 1):
                await ctx.report_progress(i, n)
            return n

        @server.tool
        async def hang(ctx: Context) -> str:
            self.started.set()
            await ctx.report_progress(1)
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
            return "late"


class Running:
    def __init__(self, app: App, url: str, task: asyncio.Task[None]) -> None:
        self.app = app
        self.url = url
        self.task = task

    async def stop(self) -> None:
        self.task.cancel()
        async with asyncio.timeout(10):
            await asyncio.gather(self.task, return_exceptions=True)


@pytest.fixture
async def running() -> AsyncGenerator[Running]:
    async with serving(App()) as live:
        yield live


@contextlib.asynccontextmanager
async def serving(app: App) -> AsyncGenerator[Running]:
    port = free_port()
    ready = asyncio.Event()
    task = asyncio.create_task(serve_async(app.server, port=port, ready=ready))
    async with asyncio.timeout(30):
        await ready.wait()
    live = Running(app, f"http://127.0.0.1:{port}/mcp", task)
    yield live
    await live.stop()


def ignore(*_: object) -> None:
    pass


def client(live: Running) -> Client:
    return Client(HttpTransport(live.url), timeout=10)


async def test_serves_requests(running: Running) -> None:
    async with client(running) as c:
        discovered = await c.discover()
        assert discovered.supported_versions == [LATEST_PROTOCOL_VERSION]
        assert discovered.capabilities.tools is not None
        result = await c.call_tool("echo", {"text": "hi"})
    assert result.text == "hi"


async def test_concurrent_calls(running: Running) -> None:
    async with client(running) as c:
        results = await asyncio.gather(*(c.call_tool("echo", {"text": str(i)}) for i in range(50)))
    assert [r.text for r in results] == [str(i) for i in range(50)]


async def test_streams_progress(running: Running) -> None:
    seen: list[float] = []
    async with client(running) as c:
        result = await c.call_tool("count", {"n": 5}, progress=lambda p, t, m: seen.append(p))
    assert seen == [1, 2, 3, 4, 5]
    assert result.structured_content == 5


async def test_timeout_cancels_tool(running: Running) -> None:
    async with client(running) as c:
        with pytest.raises(RequestTimeoutError):
            await c.call_tool("hang", timeout=0.5, progress=ignore)
    async with asyncio.timeout(5):
        await running.app.cancelled.wait()


async def test_disconnect_cancels_tool(running: Running) -> None:
    body: JSONObject = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "hang",
            "arguments": {},
            "_meta": {
                "progressToken": "p",
                "io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION,
                "io.modelcontextprotocol/clientCapabilities": {},
            },
        },
    }
    headers = {
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
        "Mcp-Method": "tools/call",
        "Mcp-Name": "hang",
    }
    async with (
        httpx2.AsyncClient() as http,
        http.stream("POST", running.url, json=body, headers=headers) as response,
    ):
        assert response.headers["content-type"].startswith("text/event-stream"), (
            await response.aread()
        )
        async with asyncio.timeout(5):
            await running.app.started.wait()
    async with asyncio.timeout(5):
        await running.app.cancelled.wait()


async def test_listen_and_graceful_shutdown(running: Running) -> None:
    async with client(running) as c, c.listen(tools=True) as subscription:
        assert subscription.acknowledged.tools_list_changed is True
        running.app.server.add_tool(lambda: "x", name="new")
        stream = aiter(subscription)
        first = await anext(stream)
        assert first.method == "notifications/tools/list_changed"
        # Shutting down with the stream open must end it cleanly, not hang.
        await running.stop()
        assert [n async for n in stream] == []
    assert running.task.done()
    assert not running.app.server._listeners  # pyright: ignore[reportPrivateUsage]


async def test_shutdown_releases_port_and_tasks(running: Running) -> None:
    async with client(running) as c:
        await c.call_tool("echo", {"text": "x"})
    await running.stop()
    port = int(running.url.split(":")[2].split("/")[0])
    # Closed connections can prevent rebinding on Linux after the listener exits.
    with socket.socket() as sock:
        sock.settimeout(5)
        with pytest.raises(ConnectionRefusedError):
            sock.connect(("127.0.0.1", port))
    leftovers = asyncio.all_tasks() - {asyncio.current_task()}
    assert not leftovers


async def test_startup_failure_raises() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        with pytest.raises(Exception):  # noqa: B017, PT011
            async with asyncio.timeout(30):
                await serve_async(Server("x"), port=port)


def answer(request: ElicitRequest) -> ElicitResult:
    return ElicitResult(action="accept", content={"name": "Ada"})


async def test_both_revisions_share_one_endpoint(running: Running) -> None:
    seen: list[float] = []
    modern = Client(HttpTransport(running.url), elicitation=answer, timeout=10)
    legacy = Client(
        HttpTransport(running.url), elicitation=answer, timeout=10, protocol_versions=[LEGACY]
    )
    async with modern, legacy:
        assert (await legacy.discover()).supported_versions == [LEGACY]
        new, old = await asyncio.gather(modern.call_tool("ask"), legacy.call_tool("ask"))
        counted = await legacy.call_tool("count", {"n": 3}, progress=lambda p, t, m: seen.append(p))
        assert [t.name for t in await legacy.list_tools()] == ["echo", "ask", "count", "hang"]
    assert new.text == f"Ada via {LATEST_PROTOCOL_VERSION}"
    assert old.text == f"Ada via {LEGACY}"
    assert counted.structured_content == 3
    assert seen == [1, 2, 3]


async def test_client_falls_back_to_a_legacy_only_server() -> None:
    async with (
        serving(App(protocol_versions=(LEGACY,))) as live,
        Client(HttpTransport(live.url), elicitation=answer, timeout=10) as c,
    ):
        assert (await c.discover()).supported_versions == [LEGACY]
        assert (await c.call_tool("ask")).text == f"Ada via {LEGACY}"


async def test_legacy_sessions(running: Running) -> None:
    initialize: JSONObject = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "raw", "version": "1"},
        },
    }
    ping: JSONObject = {"jsonrpc": "2.0", "id": 2, "method": "ping"}
    accept = {"Accept": "application/json, text/event-stream"}
    async with httpx2.AsyncClient() as http:
        opened = await http.post(running.url, json=initialize, headers=accept)
        session = {**accept, "Mcp-Session-Id": opened.headers["mcp-session-id"]}
        without = await http.post(running.url, json=ping, headers=accept)
        unknown = await http.post(running.url, json=ping, headers={**accept, "Mcp-Session-Id": "x"})
        pong = await http.post(running.url, json=ping, headers=session)
        async with http.stream("GET", running.url, headers=session) as stream:
            running.app.server.add_tool(lambda: "x", name="new")
            async for line in stream.aiter_lines():
                if line.startswith("data:"):
                    assert "notifications/tools/list_changed" in line
                    break
        deleted = await http.delete(running.url, headers=session)
        gone = await http.post(running.url, json=ping, headers=session)
    # An unsupported requested version is answered with the version the server speaks.
    assert opened.json()["result"]["protocolVersion"] == LEGACY
    assert "resultType" not in opened.json()["result"]
    assert without.status_code == 400
    assert unknown.status_code == 404
    assert pong.json() == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert deleted.status_code == 204
    assert gone.status_code == 404


async def test_stateless_only_server_rejects_initialize() -> None:
    async with (
        serving(App(protocol_versions=(LATEST_PROTOCOL_VERSION,))) as live,
        Client(HttpTransport(live.url), timeout=10, protocol_versions=[LEGACY]) as c,
    ):
        with pytest.raises(Exception, match="supported: 2026-07-28"):
            await c.list_tools()


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("size", [1, 7, 10_000])
async def test_event_stream_parsing(newline: str, size: int) -> None:
    """Every line ending, split at every kind of boundary, with fields to ignore."""
    start = '{"jsonrpc":"2.0","id":1,'
    end = '"result":{"resultType":"complete","é":"世界"}}'
    lines = ["﻿: ping", "", "event: other", "data: {}", "", "id: 1", "data:", ""]
    lines += [f"data: {start}", f"data:{end}", "", ":", ""]
    body = newline.join(lines).encode()

    async def chunks() -> AsyncGenerator[bytes]:
        for at in range(0, len(body), size):
            yield body[at : at + size]

    def handler(request: httpx2.Request) -> httpx2.Response:
        headers = {"Content-Type": "text/event-stream"}
        return httpx2.Response(200, headers=headers, content=chunks())

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        transport = HttpTransport("http://localhost/mcp", client=http)
        async with Client(transport, protocol_versions=[LATEST_PROTOCOL_VERSION]) as client:
            answer = await client.request("tools/list")
    assert answer["é"] == "世界"
