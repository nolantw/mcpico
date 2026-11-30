"""OAuth 2.1 authorization for the Streamable HTTP transport.

The core types here have no third-party dependencies. Server-side token validation lives in
:mod:`mcpico.auth.jwt` and the client-side flow in
:mod:`mcpico.auth.client`; both need the ``auth`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, Self, cast
from urllib.parse import urlsplit

import msgspec

if TYPE_CHECKING:
    from joserfc.jwk import KeySet

__all__ = [
    "AccessToken",
    "InsufficientScopeError",
    "ProtectedResource",
    "ResourceMetadata",
    "TokenVerifier",
]


def strings(value: object) -> tuple[str, ...]:
    """The strings in a JSON array (empty when ``value`` is not an array)."""
    return (
        tuple(v for v in cast(list[object], value) if isinstance(v, str))
        if isinstance(value, list)
        else ()
    )


@dataclass(frozen=True, slots=True)
class AccessToken:
    """A validated access token presented to the server."""

    token: str
    client_id: str | None = None
    subject: str | None = None
    scopes: frozenset[str] = frozenset()
    expires_at: float | None = None
    claims: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def principal(self) -> str:
        """A stable identifier for whoever the token was issued to."""
        return msgspec.json.encode([self.subject, self.client_id]).decode()


class TokenVerifier(Protocol):
    """Validates bearer tokens. Return ``None`` for an invalid, expired or foreign token."""

    async def verify(self, token: str) -> AccessToken | None: ...


class ResourceMetadata(msgspec.Struct, omit_defaults=True, frozen=True, kw_only=True):
    """OAuth 2.0 Protected Resource Metadata (RFC 9728)."""

    resource: str
    authorization_servers: list[str]
    scopes_supported: list[str] | None = None
    bearer_methods_supported: list[str] = msgspec.field(default_factory=lambda: ["header"])
    resource_name: str | None = None
    resource_documentation: str | None = None


@dataclass(frozen=True, slots=True)
class ProtectedResource:
    """Configuration for an MCP server acting as an OAuth 2.1 resource server.

    Args:
        verifier: Validates bearer tokens, including that their audience is
            ``resource``.
        resource: The canonical URI of this MCP server, e.g. ``https://mcp.example.com/mcp``.
        authorization_servers: Issuer identifiers of the trusted authorization servers.
        scopes_supported: Scopes advertised in the resource metadata.
        required_scopes: Scopes every request needs.
    """

    verifier: TokenVerifier
    resource: str
    authorization_servers: tuple[str, ...]
    scopes_supported: tuple[str, ...] | None = None
    required_scopes: tuple[str, ...] = ()
    resource_name: str | None = None
    resource_documentation: str | None = None

    def __post_init__(self) -> None:
        parts = urlsplit(self.resource)
        if not parts.scheme or not parts.netloc or parts.fragment:
            raise ValueError("resource must be an absolute URI without a fragment")
        if not self.authorization_servers:
            raise ValueError("at least one authorization server is required")

    @classmethod
    def jwt(
        cls,
        resource: str,
        *,
        issuer: str,
        jwks_uri: str | None = None,
        keys: KeySet | None = None,
        scopes_supported: tuple[str, ...] | None = None,
        required_scopes: tuple[str, ...] = (),
        resource_name: str | None = None,
        resource_documentation: str | None = None,
    ) -> Self:
        """Accept JWT access tokens issued for ``resource`` by one authorization server.

        Needs the ``auth`` extra. Give exactly one of ``jwks_uri`` or ``keys``; see
        :class:`mcpico.auth.jwt.JWTVerifier`.
        """
        from .jwt import JWTVerifier  # optional dependency

        verifier = JWTVerifier(issuer=issuer, audience=resource, jwks_uri=jwks_uri, keys=keys)
        return cls(
            verifier=verifier,
            resource=resource,
            authorization_servers=(issuer,),
            scopes_supported=scopes_supported,
            required_scopes=required_scopes,
            resource_name=resource_name,
            resource_documentation=resource_documentation,
        )

    def metadata(self) -> ResourceMetadata:
        return ResourceMetadata(
            resource=self.resource,
            authorization_servers=list(self.authorization_servers),
            scopes_supported=list(self.scopes_supported)
            if self.scopes_supported is not None
            else None,
            resource_name=self.resource_name,
            resource_documentation=self.resource_documentation,
        )


class InsufficientScopeError(Exception):
    """Raise from a handler to answer ``403 insufficient_scope`` with the scopes required."""

    def __init__(self, scopes: list[str] | tuple[str, ...], description: str | None = None) -> None:
        super().__init__(description or "insufficient scope")
        self.scopes = tuple(scopes)
        self.description = description
