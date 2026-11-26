"""A small server run as a subprocess by the stdio tests."""

import asyncio
import contextlib
import sys

from mcpico import Context, Server
from mcpico.types import LEGACY_PROTOCOL_VERSIONS

# ``legacy`` serves only the initialize-based revision.
server = Server(
    "stdio-test", protocol_versions=LEGACY_PROTOCOL_VERSIONS if "legacy" in sys.argv else None
)
cancelled = asyncio.Event()


@server.tool
async def count(n: int, ctx: Context) -> int:
    for i in range(1, n + 1):
        await ctx.report_progress(i, n)
    return n


@server.tool
def ask(ctx: Context) -> str:
    """Ask for a name; report the protocol revision in use."""
    answer = ctx.elicit("Name?", {"type": "object", "properties": {"name": {"type": "string"}}})
    return f"{(answer.content or {}).get('name')} via {ctx.protocol_version}"


@server.tool
async def slow() -> str:
    try:
        await asyncio.sleep(60)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    return "done"


@server.tool
async def was_cancelled() -> bool:
    """Wait briefly for the cancellation to arrive."""
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(5):
            await cancelled.wait()
    return cancelled.is_set()


if __name__ == "__main__":
    server.run()
