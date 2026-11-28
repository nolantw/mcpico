"""Validating JWT access tokens against an authorization server's JWKS (``auth`` extra)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Collection
from typing import Any

import httpx2
from joserfc import jwt
from joserfc.errors import JoseError
from joserfc.jwk import KeySet

from . import AccessToken, strings

__all__ = ["JWTVerifier"]


class JWTVerifier:
    """Validates RFC 9068 style JWT access tokens.

    Checks the signature, issuer, audience (which must be this MCP server, per
    RFC 8707), expiry and not-before time.

    Args:
        issuer: The expected ``iss`` claim.
        audience: The expected ``aud``: this server's canonical URI.
        jwks_uri: Where to fetch the signing keys. Refetched when a token names an
            unknown key, at most once per ``refresh_interval`` seconds.
        keys: Static signing keys, instead of ``jwks_uri``.
        algorithms: Accepted signing algorithms.
        leeway: Clock skew tolerance in seconds.
    """

    def __init__(
        self,
        *,
        issuer: str,
        audience: str,
        jwks_uri: str | None = None,
        keys: KeySet | None = None,
        algorithms: Collection[str] = ("RS256", "PS256", "ES256", "EdDSA"),
        leeway: int = 30,
        refresh_interval: float = 60.0,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        if (jwks_uri is None) == (keys is None):
            raise ValueError("give exactly one of 'jwks_uri' or 'keys'")
        self.issuer = issuer
        self.audience = audience
        self.jwks_uri = jwks_uri
        self.algorithms = list(algorithms)
        self.leeway = leeway
        self.refresh_interval = refresh_interval
        self._keys = keys
        self._fetched = float("-inf")  # The first fetch must bypass the refresh interval.
        self._lock = asyncio.Lock()
        self._client = client

    async def _refresh(self) -> None:
        if self.jwks_uri is None or time.monotonic() - self._fetched < self.refresh_interval:
            return
        async with self._lock:
            if time.monotonic() - self._fetched < self.refresh_interval:
                return
            client = self._client or httpx2.AsyncClient(timeout=10.0)
            try:
                response = await client.get(self.jwks_uri)
                response.raise_for_status()
                self._keys = KeySet.import_key_set(response.json())
            finally:
                if self._client is None:
                    await client.aclose()
            self._fetched = time.monotonic()

    def _decode(self, token: str) -> jwt.Token | None:
        if self._keys is None:
            return None
        try:
            return jwt.decode(token, self._keys, algorithms=self.algorithms)
        except JoseError:
            return None

    async def verify(self, token: str) -> AccessToken | None:
        if self._keys is None:
            await self._refresh()
        decoded = self._decode(token)
        if decoded is None and self.jwks_uri is not None:
            await self._refresh()  # the signing key may have rotated
            decoded = self._decode(token)
        if decoded is None:
            return None
        registry = jwt.JWTClaimsRegistry(
            leeway=self.leeway,
            iss={"essential": True, "value": self.issuer},
            aud={"essential": True, "value": self.audience},
            exp={"essential": True},
        )
        try:
            registry.validate(decoded.claims)
        except JoseError:
            return None
        return _access_token(token, decoded.claims)


def _access_token(token: str, claims: dict[str, Any]) -> AccessToken:
    scope = claims.get("scope")
    if isinstance(scope, str):
        scopes = frozenset(scope.split())
    else:
        scopes = frozenset(strings(claims.get("scp")))
    client_id = claims.get("client_id", claims.get("azp"))
    exp = claims.get("exp")
    return AccessToken(
        token=token,
        client_id=client_id if isinstance(client_id, str) else None,
        subject=claims.get("sub") if isinstance(claims.get("sub"), str) else None,
        scopes=scopes,
        expires_at=float(exp) if isinstance(exp, int | float) else None,
        claims=claims,
    )
