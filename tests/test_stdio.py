"""Integration tests running a server as a subprocess over stdio."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

from mcpico import Client, StdioTransport
from mcpico.errors import ConnectionClosedError, RequestTimeoutError
from mcpico.types import LATEST_PROTOCOL_VERSION, ElicitRequest, ElicitResult, TextContent

SERVER = Path(__file__).with_name("stdio_server.py")


def transport(*args: str | Path, shutdown_timeout: float = 5.0) -> StdioTransport:
    return StdioTransport(sys.executable, list(args) or [SERVER], shutdown_timeout=shutdown_timeout)


async def test_calls_with_progress() -> None:
    seen: list[float] = []
    async with Client(transport()) as client:
        tools = await client.list_tools()
        results = await asyncio.gather(
            *(client.call_tool("count", {"n": n}) for n in range(1, 11)),
            client.call_tool("count", {"n": 3}, progress=lambda p, t, m: seen.append(p)),
        )
    assert {t.name for t in tools} == {"ask", "count", "slow", "was_cancelled"}
    assert [r.structured_content for r in results] == [*range(1, 11), 3]
    assert seen == [1, 2, 3]


async def test_timeout_sends_cancellation() -> None:
    async with Client(transport()) as client:
        await client.discover()  # the server is running before the clock starts
        with pytest.raises(RequestTimeoutError):
            await client.call_tool("slow", timeout=0.5)
        result = await client.call_tool("was_cancelled")
    assert result.structured_content is True


async def test_close_lets_server_exit() -> None:
    t = transport()
    async with Client(t) as client:
        await client.discover()
        process = t._process  # pyright: ignore[reportPrivateUsage]
    assert process is not None
    assert process.returncode == 0


async def test_close_terminates_unresponsive_server() -> None:
    t = transport("-c", "import time; time.sleep(60)", shutdown_timeout=0.5)
    await t.start()
    process = t._process  # pyright: ignore[reportPrivateUsage]
    started = time.monotonic()
    await t.close()
    assert time.monotonic() - started < 5
    assert process is not None
    assert process.returncode is not None


def answer(request: ElicitRequest) -> ElicitResult:
    return ElicitResult(action="accept", content={"name": "Ada"})


@pytest.mark.parametrize(
    ("server_args", "versions", "expected"),
    [
        ((), None, LATEST_PROTOCOL_VERSION),
        ((), ["2025-11-25"], "2025-11-25"),
        (("legacy",), None, "2025-11-25"),
    ],
)
async def test_both_protocol_revisions(
    server_args: tuple[str, ...], versions: list[str] | None, expected: str
) -> None:
    seen: list[float] = []
    t = transport(SERVER, *server_args)
    async with Client(t, elicitation=answer, protocol_versions=versions) as client:
        discovered = await client.discover()
        asked = await client.call_tool("ask")
        counted = await client.call_tool("count", {"n": 3}, progress=lambda p, t, m: seen.append(p))
    assert discovered.supported_versions == [expected]
    block = asked.content[0]
    assert isinstance(block, TextContent)
    assert block.text == f"Ada via {expected}"
    assert counted.structured_content == 3
    assert seen == [1, 2, 3]


async def test_requests_fail_at_once_after_an_oversized_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("mcpico.stdio.MAX_LINE", 1024)
    # The process stays alive and keeps reading after its output can no longer be read.
    t = transport("-c", "import sys; print('x' * 5000, flush=True); sys.stdin.read()")
    async with Client(t, protocol_versions=[LATEST_PROTOCOL_VERSION], timeout=10) as client:
        for _ in range(2):
            with pytest.raises(ConnectionClosedError):
                await client.list_tools()
