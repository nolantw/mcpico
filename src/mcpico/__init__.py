"""MCPico: a lightweight, fully typed Python SDK for the Model Context Protocol."""

from ._client import Client, Subscription
from ._context import Context
from ._server import Server
from ._transport import MemoryTransport, SessionTransport, Transport
from .errors import MCPError
from .stdio import StdioTransport

__all__ = [
    "Client",
    "Context",
    "MCPError",
    "MemoryTransport",
    "Server",
    "SessionTransport",
    "StdioTransport",
    "Subscription",
    "Transport",
]

__version__ = "0.1.0"
