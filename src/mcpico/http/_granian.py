"""Running an ASGI application in-process with Granian's embedded server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger("mcpico.http")

_STARTUP_TIMEOUT = 30.0
_SHUTDOWN_TIMEOUT = 30.0


async def _wait_listening(host: str, port: int, server: asyncio.Task[None]) -> None:
    """Return once the socket accepts connections; fail if the server dies first."""
    probe = "127.0.0.1" if host in ("0.0.0.0", "") else "::1" if host == "::" else host
    async with asyncio.timeout(_STARTUP_TIMEOUT):
        while True:
            if server.done():
                server.result()
                raise RuntimeError("the HTTP server stopped during startup")
            try:
                _, writer = await asyncio.open_connection(probe, port)
            except OSError:
                await asyncio.sleep(0.02)
                continue
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            return


async def run_asgi(
    app: Any,
    *,
    host: str,
    port: int,
    ssl_cert: Path | None,
    ssl_key: Path | None,
    ready: asyncio.Event | None,
    before_stop: Callable[[], None],
) -> None:
    """Serve ``app`` until cancelled, then shut down gracefully (lifespan included).

    ``before_stop`` ends long-lived streams; Granian waits for open connections to
    finish before it runs the application's shutdown.
    """
    from granian.constants import Interfaces
    from granian.server.embed import Server as Granian

    granian = Granian(
        app,
        address=host,
        port=port,
        interface=Interfaces.ASGI,
        ssl_cert=ssl_cert,
        ssl_key=ssl_key,
        # Granian would otherwise replace the application's logging configuration.
        log_enabled=False,
    )
    task = asyncio.create_task(granian.serve())
    try:
        await _wait_listening(host, port, task)
        scheme = "https" if ssl_cert else "http"
        logger.info("serving MCP on %s://%s:%d", scheme, host, port)
        if ready is not None:
            ready.set()
        await asyncio.shield(task)
    finally:
        if not task.done():
            before_stop()
            granian.stop()  # type: ignore[no-untyped-call]
            try:
                async with asyncio.timeout(_SHUTDOWN_TIMEOUT):
                    await asyncio.shield(task)
            except TimeoutError:
                logger.warning("HTTP server did not stop in %ss; abandoning it", _SHUTDOWN_TIMEOUT)
                task.cancel()
        # The embedded server never releases its listening socket itself (Granian 2.8).
        granian._shd = None  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
