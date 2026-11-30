"""MCPico: a lightweight Python SDK for the Model Context Protocol."""

from importlib.metadata import version

from ._client import Client, ElicitationHandler, ProgressHandler, Subscription
from ._context import Context
from ._server import CompletionHandler, HttpOptions, Server
from ._transport import MemoryTransport, SessionTransport, Transport
from .errors import MCPError
from .stdio import StdioTransport

__all__ = [
    "Client",
    "CompletionHandler",
    "Context",
    "ElicitationHandler",
    "HttpOptions",
    "MCPError",
    "MemoryTransport",
    "ProgressHandler",
    "Server",
    "SessionTransport",
    "StdioTransport",
    "Subscription",
    "Transport",
]

__version__ = version("mcpico")
