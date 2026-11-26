"""A small server run as a subprocess by the stdio tests."""

import asyncio
import contextlib

from mcpico import Context, Server

server = Server("stdio-test")
cancelled = asyncio.Event()


@server.tool
async def count(n: int, ctx: Context) -> int:
    for i in range(1, n + 1):
        await ctx.report_progress(i, n)
    return n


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
