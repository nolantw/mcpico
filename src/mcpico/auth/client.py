"""OAuth 2.1 for MCP clients, as an :class:`httpx2.Auth` (``auth`` extra).

Implements authorization server discovery (RFC 9728, RFC 8414, OpenID Connect
Discovery), the authorization code flow with PKCE (S256), resource indicators
(RFC 8707), issuer identification (RFC 9207), refresh tokens, step-up
authorization for ``insufficient_scope`` challenges, and the client credentials
grant. Clients are identified by pre-registered credentials or a Client ID
Metadata Document.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
import threading
import time
import webbrowser
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Protocol, override
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import httpx2
from authlib.common.security import generate_token

from ..jsonrpc import as_object
from . import strings

__all__ = [
    "AuthorizationError",
    "AuthorizeCallback",
    "ClientCredentials",
    "InMemoryTokenStorage",
    "LoopbackBrowser",
    "OAuth",
    "TokenStorage",
    "Tokens",
]

type AuthorizeCallback = Callable[[str], Awaitable[str]]

_AUTH_PARAM = re.compile(r'([A-Za-z0-9_\-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,]+))')
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_ATTEMPTS = 2


def _s256(verifier: str) -> str:
    """The PKCE S256 code challenge for ``verifier`` (RFC 7636, section 4.2)."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


class LoopbackBrowser:
    """An ``authorize`` callback for :class:`OAuth` that uses the system browser.

    Opens the authorization URL and waits for the authorization server to redirect
    back to a local HTTP listener (RFC 8252, section 7.3)::

        browser = LoopbackBrowser()
        auth = OAuth(authorize=browser, redirect_uri=browser.redirect_uri)

    Args:
        port: The local port to listen on; it must match the registered redirect URI.
        host: The loopback address to listen on.
        path: The redirect URI's path.
        timeout: Seconds to wait for the redirect.
        open_browser: Opens a URL for the user.
    """

    def __init__(
        self,
        port: int = 8765,
        *,
        host: str = "127.0.0.1",
        path: str = "/callback",
        timeout: float = 300.0,
        open_browser: Callable[[str], object] = webbrowser.open,
    ) -> None:
        self.host = host
        self.port = port
        self.path = path
        self.timeout = timeout
        self.open_browser = open_browser
        self.redirect_uri = f"http://{host}:{port}{path}"

    async def __call__(self, url: str) -> str:
        callback: list[str] = []
        path, redirect_uri = self.path, self.redirect_uri

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if urlsplit(self.path).path != path:
                    self.send_error(404)
                    return
                callback.append(redirect_uri + self.path.removeprefix(path))
                body = b"Authorization complete. You can close this window."
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            @override
            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = HTTPServer((self.host, self.port), Handler)  # bind before opening
        server.timeout = 0.5
        stop = threading.Event()
        deadline = time.monotonic() + self.timeout

        def serve() -> None:
            with server:
                while not callback and not stop.is_set() and time.monotonic() < deadline:
                    server.handle_request()

        try:
            self.open_browser(url)
            await asyncio.to_thread(serve)
        finally:
            stop.set()  # also ends the thread if this task is cancelled
        if not callback:
            raise AuthorizationError("timed out waiting for the authorization redirect")
        return callback[0]


class AuthorizationError(Exception):
    """The OAuth flow failed."""


@dataclass(frozen=True, slots=True)
class ClientCredentials:
    """A client registered with an authorization server ahead of time."""

    client_id: str
    client_secret: str | None = None


@dataclass(slots=True)
class Tokens:
    access_token: str
    refresh_token: str | None = None
    expires_at: float | None = None
    scopes: frozenset[str] = field(default_factory=frozenset[str])

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and time.time() >= self.expires_at - 30


class TokenStorage(Protocol):
    """Persists tokens, keyed by MCP server resource and authorization server issuer."""

    async def get(self, resource: str, issuer: str) -> Tokens | None: ...

    async def set(self, resource: str, issuer: str, tokens: Tokens) -> None: ...


class InMemoryTokenStorage:
    """Keeps tokens for the lifetime of the process."""

    def __init__(self) -> None:
        self._tokens: dict[tuple[str, str], Tokens] = {}

    async def get(self, resource: str, issuer: str) -> Tokens | None:
        return self._tokens.get((resource, issuer))

    async def set(self, resource: str, issuer: str, tokens: Tokens) -> None:
        self._tokens[(resource, issuer)] = tokens


def parse_challenge(header: str) -> dict[str, str]:
    """Parse the parameters of a ``Bearer`` ``WWW-Authenticate`` challenge."""
    scheme, _, rest = header.strip().partition(" ")
    if scheme.lower() != "bearer":
        return {}
    return {
        m.group(1).lower(): m.group(2).replace('\\"', '"') if m.group(2) is not None else m.group(3)
        for m in _AUTH_PARAM.finditer(rest)
    }


def _canonical(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path.rstrip("/") if parts.path != "/" else ""
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def _require_https(url: str, what: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS):
        raise AuthorizationError(f"{what} must use HTTPS: {url}")


def _well_known(base: str, suffix: str, *, insert: bool = True) -> str:
    parts = urlsplit(base)
    path = parts.path.rstrip("/")
    full = f"/.well-known/{suffix}{path}" if insert else f"{path}/.well-known/{suffix}"
    return urlunsplit((parts.scheme, parts.netloc, full, "", ""))


@dataclass(frozen=True, slots=True)
class _Server:
    resource: str
    issuer: str
    metadata: dict[str, Any]
    scopes_supported: tuple[str, ...]


class OAuth(httpx2.Auth):
    """Authorizes MCP requests with OAuth 2.1 access tokens.

    Args:
        authorize: Opens the authorization URL for the user (e.g. in a browser) and
            returns the full redirect URL the user arrived at. Without it, the client
            credentials grant is used, which needs ``credentials`` with a secret.
        redirect_uri: The registered redirect URI (``https`` or ``localhost``).
        credentials: Pre-registered client credentials, keyed by authorization
            server issuer. Preferred when available.
        client_metadata_url: An ``https`` URL hosting this client's Client ID
            Metadata Document, used when the authorization server supports it.
        scopes: Scopes to request when the server gives no guidance.
        storage: Where tokens are kept (default: in memory).
    """

    requires_request_body = True

    def __init__(
        self,
        *,
        authorize: AuthorizeCallback | None = None,
        redirect_uri: str | None = None,
        credentials: Mapping[str, ClientCredentials] | None = None,
        client_metadata_url: str | None = None,
        scopes: list[str] | None = None,
        storage: TokenStorage | None = None,
        client: httpx2.AsyncClient | None = None,
    ) -> None:
        if authorize is not None:
            if redirect_uri is None:
                raise ValueError("'redirect_uri' is required with 'authorize'")
            _require_https(redirect_uri, "redirect_uri")
        if client_metadata_url is not None:
            parts = urlsplit(client_metadata_url)
            if parts.scheme != "https" or parts.path in ("", "/"):
                raise ValueError("client_metadata_url must be an https URL with a path")
        self.authorize = authorize
        self.redirect_uri = redirect_uri
        self.credentials: dict[str, ClientCredentials] = (
            dict(credentials) if credentials is not None else {}
        )
        self.client_metadata_url = client_metadata_url
        self.scopes = list(scopes or [])
        self.storage: TokenStorage = storage or InMemoryTokenStorage()
        self._http = client
        self._servers: dict[str, _Server] = {}
        self._requested: dict[str, set[str]] = {}
        self._lock = asyncio.Lock()

    # --- httpx2.Auth ---------------------------------------------------------------------

    @override
    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        url = _canonical(str(request.url))
        server = self._servers.get(url)
        if server is not None and (tokens := await self._valid_tokens(server)) is not None:
            request.headers["Authorization"] = f"Bearer {tokens.access_token}"
        response = yield request
        for _ in range(_MAX_ATTEMPTS):
            if response.status_code not in (401, 403):
                return
            challenge = parse_challenge(response.headers.get("www-authenticate", ""))
            if response.status_code == 403 and challenge.get("error") != "insufficient_scope":
                return
            async with self._lock:
                server = await self._discover(url, challenge)
                tokens = await self._obtain(server, challenge)
            request.headers["Authorization"] = f"Bearer {tokens.access_token}"
            response = yield request

    # --- Discovery -----------------------------------------------------------------------

    async def _get_json(self, url: str) -> dict[str, Any] | None:
        client = self._http or httpx2.AsyncClient(timeout=30.0)
        try:
            response = await client.get(url, headers={"Accept": "application/json"})
            if response.status_code != 200:
                return None
            return as_object(response.json())
        except (httpx2.HTTPError, ValueError):
            return None
        finally:
            if self._http is None:
                await client.aclose()

    async def _discover(self, url: str, challenge: dict[str, str]) -> _Server:
        if (known := self._servers.get(url)) is not None and "resource_metadata" not in challenge:
            return known
        candidates = (
            [challenge["resource_metadata"]]
            if "resource_metadata" in challenge
            else [
                _well_known(url, "oauth-protected-resource"),
                _well_known(_origin(url), "oauth-protected-resource"),
            ]
        )
        prm = None
        for candidate in candidates:
            if (prm := await self._get_json(candidate)) is not None:
                break
        if prm is None:
            raise AuthorizationError(f"no protected resource metadata found for {url}")
        resource = prm.get("resource")
        if not isinstance(resource, str) or not _covers(_canonical(resource), url):
            raise AuthorizationError(
                f"protected resource metadata names a different resource: {resource!r}"
            )
        issuers = strings(prm.get("authorization_servers"))
        if not issuers:
            raise AuthorizationError("protected resource metadata lists no authorization servers")
        issuer = issuers[0]
        _require_https(issuer, "authorization server")
        metadata = await self._authorization_server_metadata(issuer)
        scopes = strings(prm.get("scopes_supported"))
        server = _Server(_canonical(resource), issuer, metadata, scopes)
        self._servers[url] = server
        return server

    async def _authorization_server_metadata(self, issuer: str) -> dict[str, Any]:
        has_path = urlsplit(issuer).path.strip("/") != ""
        candidates = [
            _well_known(issuer, "oauth-authorization-server"),
            _well_known(issuer, "openid-configuration"),
        ]
        if has_path:
            candidates.append(_well_known(issuer, "openid-configuration", insert=False))
        for candidate in candidates:
            metadata = await self._get_json(candidate)
            if metadata is None:
                continue
            if metadata.get("issuer") != issuer:
                raise AuthorizationError(
                    f"authorization server metadata at {candidate} has a different issuer"
                )
            for endpoint in ("authorization_endpoint", "token_endpoint"):
                if isinstance(value := metadata.get(endpoint), str):
                    _require_https(value, endpoint)
            return metadata
        raise AuthorizationError(f"no authorization server metadata found for {issuer}")

    # --- Tokens --------------------------------------------------------------------------

    async def _valid_tokens(self, server: _Server) -> Tokens | None:
        tokens = await self.storage.get(server.resource, server.issuer)
        if tokens is None or not tokens.expired:
            return tokens
        if tokens.refresh_token is None:
            return None
        try:
            return await self._refresh(server, tokens)
        except AuthorizationError:
            return None

    def _client(self, server: _Server) -> ClientCredentials:
        if (credentials := self.credentials.get(server.issuer)) is not None:
            return credentials
        if self.client_metadata_url is not None and server.metadata.get(
            "client_id_metadata_document_supported"
        ):
            return ClientCredentials(self.client_metadata_url)
        raise AuthorizationError(
            f"no client registration for {server.issuer}: give pre-registered credentials "
            "or a client_metadata_url the authorization server supports"
        )

    async def _obtain(self, server: _Server, challenge: dict[str, str]) -> Tokens:
        requested = self._requested.setdefault(server.resource, set())
        if challenge.get("error") == "invalid_token":
            stored = await self.storage.get(server.resource, server.issuer)
            if stored is not None and stored.refresh_token is not None:
                try:
                    return await self._refresh(server, stored)
                except AuthorizationError:
                    pass
        # Step-up: union of what was asked for before and what the challenge requires.
        scopes: set[str] = set(challenge["scope"].split()) if "scope" in challenge else set()
        if not scopes and not requested:
            scopes = set(self.scopes or server.scopes_supported)
        requested |= scopes
        client = self._client(server)
        if self.authorize is None:
            tokens = await self._client_credentials(server, client, requested)
        else:
            tokens = await self._authorization_code(server, client, requested)
        await self.storage.set(server.resource, server.issuer, tokens)
        return tokens

    async def _authorization_code(
        self, server: _Server, client: ClientCredentials, scopes: set[str]
    ) -> Tokens:
        assert self.authorize is not None
        assert self.redirect_uri is not None
        metadata = server.metadata
        if "S256" not in (metadata.get("code_challenge_methods_supported") or []):
            raise AuthorizationError("the authorization server does not support PKCE with S256")
        endpoint = metadata.get("authorization_endpoint")
        if not isinstance(endpoint, str):
            raise AuthorizationError("the authorization server has no authorization endpoint")
        verifier = generate_token(64)
        state = generate_token(32)
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": client.client_id,
            "redirect_uri": self.redirect_uri,
            "state": state,
            "code_challenge": _s256(verifier),
            "code_challenge_method": "S256",
            "resource": server.resource,
        }
        if scopes:
            params["scope"] = " ".join(sorted(scopes))
        separator = "&" if urlsplit(endpoint).query else "?"
        callback = await self.authorize(f"{endpoint}{separator}{urlencode(params)}")
        query = {k: v[0] for k, v in parse_qs(urlsplit(callback).query).items()}
        iss = query.get("iss")
        if iss is not None and iss != server.issuer:
            raise AuthorizationError("authorization response came from a different issuer")
        if iss is None and metadata.get("authorization_response_iss_parameter_supported") is True:
            raise AuthorizationError("authorization response is missing the required 'iss'")
        if query.get("state") != state:
            raise AuthorizationError("authorization response has a mismatched state")
        if "error" in query:
            raise AuthorizationError(
                f"authorization failed: {query['error']} {query.get('error_description', '')}"
            )
        if "code" not in query:
            raise AuthorizationError("authorization response has no code")
        return await self._token_request(
            server,
            client,
            {
                "grant_type": "authorization_code",
                "code": query["code"],
                "redirect_uri": self.redirect_uri,
                "code_verifier": verifier,
                "resource": server.resource,
            },
            scopes,
        )

    async def _client_credentials(
        self, server: _Server, client: ClientCredentials, scopes: set[str]
    ) -> Tokens:
        if client.client_secret is None:
            raise AuthorizationError("the client credentials grant needs a client secret")
        data = {"grant_type": "client_credentials", "resource": server.resource}
        if scopes:
            data["scope"] = " ".join(sorted(scopes))
        return await self._token_request(server, client, data, scopes)

    async def _refresh(self, server: _Server, tokens: Tokens) -> Tokens:
        assert tokens.refresh_token is not None
        data = {
            "grant_type": "refresh_token",
            "refresh_token": tokens.refresh_token,
            "resource": server.resource,
        }
        refreshed = await self._token_request(
            server, self._client(server), data, set(tokens.scopes)
        )
        if refreshed.refresh_token is None:
            refreshed.refresh_token = tokens.refresh_token
        await self.storage.set(server.resource, server.issuer, refreshed)
        return refreshed

    async def _token_request(
        self, server: _Server, client: ClientCredentials, data: dict[str, str], scopes: set[str]
    ) -> Tokens:
        endpoint = server.metadata.get("token_endpoint")
        if not isinstance(endpoint, str):
            raise AuthorizationError("the authorization server has no token endpoint")
        auth: httpx2.Auth | None = None
        if client.client_secret is not None:
            methods = server.metadata.get("token_endpoint_auth_methods_supported") or [
                "client_secret_basic"
            ]
            if "client_secret_basic" in methods:
                auth = httpx2.BasicAuth(client.client_id, client.client_secret)
            else:
                data = {
                    **data,
                    "client_id": client.client_id,
                    "client_secret": client.client_secret,
                }
        else:
            data = {**data, "client_id": client.client_id}
        http = self._http or httpx2.AsyncClient(timeout=30.0)
        try:
            response = await http.post(endpoint, data=data, auth=auth or httpx2.USE_CLIENT_DEFAULT)
            body: object = response.json()
        except (httpx2.HTTPError, ValueError) as exc:
            raise AuthorizationError(f"token request failed: {exc}") from None
        finally:
            if self._http is None:
                await http.aclose()
        token = as_object(body) or {}
        access_token = token.get("access_token")
        if response.status_code != 200 or not isinstance(access_token, str) or not access_token:
            # Only the error fields: a malformed success response may hold credentials.
            detail = f"{token.get('error', '')} {token.get('error_description', '')}".strip()
            raise AuthorizationError(
                f"token request failed: {response.status_code} {detail or 'no access token'}"
            )
        refresh_token = token.get("refresh_token")
        expires_in = token.get("expires_in")
        granted = token.get("scope")
        return Tokens(
            access_token=access_token,
            refresh_token=refresh_token if isinstance(refresh_token, str) else None,
            expires_at=time.time() + float(expires_in)
            if isinstance(expires_in, int | float)
            else None,
            scopes=frozenset(granted.split()) if isinstance(granted, str) else frozenset(scopes),
        )


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def _covers(resource: str, url: str) -> bool:
    """Whether the metadata's ``resource`` identifies the server at ``url``."""
    r, u = urlsplit(resource), urlsplit(url)
    return (r.scheme, r.netloc) == (u.scheme, u.netloc) and (
        u.path == r.path or u.path.startswith(r.path.rstrip("/") + "/") or r.path in ("", "/")
    )
