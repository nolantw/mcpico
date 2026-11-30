"""OAuth 2.1: token validation, the protected resource endpoint, and the client flow."""

from __future__ import annotations

import base64
import hashlib
import secrets
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2
import msgspec
import pytest
from joserfc import jwt
from joserfc.jwk import ECKey, KeySet
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from mcpico import Client, Context, Server
from mcpico.auth import AccessToken, InsufficientScopeError, ProtectedResource
from mcpico.auth.client import (
    AuthorizationError,
    ClientCredentials,
    LoopbackBrowser,
    OAuth,
    parse_challenge,
)
from mcpico.auth.jwt import JWTVerifier
from mcpico.http import HttpTransport, create_app
from mcpico.types import LATEST_PROTOCOL_VERSION, TextContent

ISSUER = "http://localhost/as"
RESOURCE = "http://localhost/mcp"
KEY = ECKey.generate_key("P-256", parameters={"kid": "k1"})
KEYS = KeySet([KEY])


def token(**claims: Any) -> str:
    now = int(time.time())
    base = {"iss": ISSUER, "aud": RESOURCE, "sub": "alice", "exp": now + 300, "iat": now}
    return jwt.encode({"alg": "ES256", "kid": "k1"}, {**base, **claims}, KEYS)


def verifier() -> JWTVerifier:
    return JWTVerifier(issuer=ISSUER, audience=RESOURCE, keys=KEYS)


# --- Token validation -----------------------------------------------------------------


async def test_jwt_verifier_accepts_valid_tokens() -> None:
    access = await verifier().verify(token(scope="read write", client_id="app"))
    assert access is not None
    assert access.scopes == {"read", "write"}
    assert (access.subject, access.client_id) == ("alice", "app")
    scp = await verifier().verify(token(scp=["read"]))
    assert scp is not None
    assert scp.scopes == {"read"}


@pytest.mark.parametrize(
    "claims",
    [
        {"aud": "http://localhost/other"},  # issued for a different resource
        {"iss": "http://evil.example"},
        {"exp": int(time.time()) - 3600},
    ],
)
async def test_jwt_verifier_rejects(claims: dict[str, Any]) -> None:
    assert await verifier().verify(token(**claims)) is None


async def test_jwt_verifier_rejects_foreign_keys_and_garbage() -> None:
    other = KeySet([ECKey.generate_key("P-256", parameters={"kid": "k1"})])
    forged = jwt.encode({"alg": "ES256", "kid": "k1"}, {"iss": ISSUER, "aud": RESOURCE}, other)
    assert await verifier().verify(forged) is None
    assert await verifier().verify("not-a-jwt") is None


async def test_jwt_verifier_fetches_jwks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mcpico.auth.jwt.time", SimpleNamespace(monotonic=lambda: 0.0))
    jwks = KEYS.as_dict()

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=jwks)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        remote = JWTVerifier(
            issuer=ISSUER, audience=RESOURCE, jwks_uri="https://as/jwks", client=http
        )
        assert await remote.verify(token()) is not None


def test_parse_challenge() -> None:
    header = 'Bearer resource_metadata="https://x/y", error="insufficient_scope", scope="a b"'
    assert parse_challenge(header) == {
        "resource_metadata": "https://x/y",
        "error": "insufficient_scope",
        "scope": "a b",
    }
    assert parse_challenge("Basic realm=x") == {}


# --- A world with an MCP server and an authorization server ---------------------------


class AuthorizationServer:
    """Just enough of an OAuth 2.1 authorization server for the client flow."""

    def __init__(self) -> None:
        self.codes: dict[str, dict[str, str]] = {}
        self.authorizations: list[dict[str, str]] = []
        self.grants: list[dict[str, str]] = []

    def metadata(self, _: Request) -> Response:
        return JSONResponse(
            {
                "issuer": ISSUER,
                "authorization_endpoint": f"{ISSUER}/authorize",
                "token_endpoint": f"{ISSUER}/token",
                "code_challenge_methods_supported": ["S256"],
                "authorization_response_iss_parameter_supported": True,
            }
        )

    async def authorize(self, url: str) -> str:
        """Act as the user approving the request in a browser."""
        query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        self.authorizations.append(query)
        assert query["code_challenge_method"] == "S256"
        code = secrets.token_urlsafe()
        self.codes[code] = query
        callback = {"code": code, "state": query["state"], "iss": ISSUER}
        return f"{query['redirect_uri']}?{urlencode(callback)}"

    async def token(self, request: Request) -> Response:
        form = {k: v[0] for k, v in parse_qs((await request.body()).decode()).items()}
        self.grants.append(form)
        if form["grant_type"] == "authorization_code":
            grant = self.codes.pop(form["code"])
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != grant["code_challenge"]:
                return JSONResponse({"error": "invalid_grant"}, status_code=400)
            scope = grant.get("scope", "")
        elif form["grant_type"] == "client_credentials":
            if (
                request.headers.get("authorization")
                != "Basic " + base64.b64encode(b"svc:secret").decode()
            ):
                return JSONResponse({"error": "invalid_client"}, status_code=401)
            scope = form.get("scope", "")
        else:
            return JSONResponse({"error": "unsupported_grant_type"}, status_code=400)
        assert form["resource"] == RESOURCE
        return JSONResponse(
            {
                "access_token": token(scope=scope, aud=form["resource"]),
                "token_type": "Bearer",
                "expires_in": 300,
                "scope": scope,
            }
        )


def make_server() -> Server:
    server = Server("protected")

    @server.tool
    def whoami(ctx: Context) -> str:
        assert ctx.access_token is not None
        return ctx.access_token.subject or ""

    @server.tool
    def admin(ctx: Context) -> str:
        assert ctx.access_token is not None
        if "admin" not in ctx.access_token.scopes:
            raise InsufficientScopeError(["read", "admin"], 'needs "admin"')
        return "ok"

    return server


def world(as_: AuthorizationServer) -> Starlette:
    protected = ProtectedResource(
        verifier=verifier(),
        resource=RESOURCE,
        authorization_servers=(ISSUER,),
        scopes_supported=("read", "admin"),
        required_scopes=("read",),
    )
    mcp = create_app(make_server(), auth=protected)
    return Starlette(
        routes=[
            Route("/.well-known/oauth-authorization-server/as", as_.metadata),
            Route("/as/token", as_.token, methods=["POST"]),
            Mount("/", app=mcp),
        ]
    )


def http_client(app: Starlette) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))


HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
    "Mcp-Method": "tools/list",
}
BODY: dict[str, Any] = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {
        "_meta": {
            "io.modelcontextprotocol/protocolVersion": LATEST_PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
    },
}


async def test_endpoint_challenges_and_metadata() -> None:
    async with http_client(world(AuthorizationServer())) as http:
        missing = await http.post(RESOURCE, json=BODY, headers=HEADERS)
        invalid = await http.post(
            RESOURCE, json=BODY, headers={**HEADERS, "Authorization": "Bearer nope"}
        )
        narrow = await http.post(
            RESOURCE, json=BODY, headers={**HEADERS, "Authorization": f"Bearer {token()}"}
        )
        ok = await http.post(
            RESOURCE,
            json=BODY,
            headers={**HEADERS, "Authorization": f"Bearer {token(scope='read')}"},
        )
        prm = await http.get("http://localhost/.well-known/oauth-protected-resource/mcp")
    metadata_url = "http://localhost/.well-known/oauth-protected-resource/mcp"
    assert missing.status_code == 401
    assert parse_challenge(missing.headers["www-authenticate"]) == {
        "resource_metadata": metadata_url,
        "scope": "read",
    }
    assert invalid.status_code == 401
    assert parse_challenge(invalid.headers["www-authenticate"])["error"] == "invalid_token"
    assert narrow.status_code == 403
    assert parse_challenge(narrow.headers["www-authenticate"])["error"] == "insufficient_scope"
    assert ok.status_code == 200
    assert prm.json() == {
        "resource": RESOURCE,
        "authorization_servers": [ISSUER],
        "scopes_supported": ["read", "admin"],
        "bearer_methods_supported": ["header"],
    }


async def test_authorization_code_flow_with_step_up() -> None:
    as_ = AuthorizationServer()
    app = world(as_)
    async with http_client(app) as http:
        oauth = OAuth(
            authorize=as_.authorize,
            redirect_uri="http://localhost:8765/callback",
            credentials={ISSUER: ClientCredentials("app")},
            client=http,
        )
        async with Client(HttpTransport(RESOURCE, auth=oauth, client=http)) as client:
            who = await client.call_tool("whoami")
            again = await client.call_tool("whoami")  # reuses the stored token
            admin = await client.call_tool("admin")
    assert who.content == [TextContent(text="alice")]
    assert not again.is_error
    assert not admin.is_error
    first, second = as_.authorizations
    assert first["resource"] == RESOURCE
    assert first["scope"] == "read"
    assert set(second["scope"].split()) == {"read", "admin"}  # step-up keeps earlier scopes
    assert [g["grant_type"] for g in as_.grants] == ["authorization_code"] * 2


async def test_client_credentials_flow() -> None:
    as_ = AuthorizationServer()
    async with http_client(world(as_)) as http:
        oauth = OAuth(credentials={ISSUER: ClientCredentials("svc", "secret")}, client=http)
        async with Client(HttpTransport(RESOURCE, auth=oauth, client=http)) as client:
            result = await client.call_tool("whoami")
    assert not result.is_error
    assert as_.grants[0]["grant_type"] == "client_credentials"


async def test_flow_refuses_issuer_mix_up() -> None:
    as_ = AuthorizationServer()

    async def attacker(url: str) -> str:
        callback = await as_.authorize(url)
        return callback.replace("iss=http%3A%2F%2Flocalhost%2Fas", "iss=http%3A%2F%2Fevil")

    async with http_client(world(as_)) as http:
        oauth = OAuth(
            authorize=attacker,
            redirect_uri="http://localhost:8765/callback",
            credentials={ISSUER: ClientCredentials("app")},
            client=http,
        )
        async with Client(HttpTransport(RESOURCE, auth=oauth, client=http)) as client:
            with pytest.raises(AuthorizationError, match="issuer"):
                await client.call_tool("whoami")


def test_oauth_requires_secure_redirects() -> None:
    with pytest.raises(AuthorizationError, match="HTTPS"):
        OAuth(authorize=AuthorizationServer().authorize, redirect_uri="http://example.com/cb")


def test_protected_resource_jwt() -> None:
    resource = ProtectedResource.jwt(RESOURCE, issuer=ISSUER, keys=KEYS, required_scopes=("read",))
    assert resource.authorization_servers == (ISSUER,)
    assert resource.required_scopes == ("read",)
    assert isinstance(resource.verifier, JWTVerifier)
    assert (resource.verifier.issuer, resource.verifier.audience) == (ISSUER, RESOURCE)
    with pytest.raises(ValueError, match="exactly one"):
        ProtectedResource.jwt(RESOURCE, issuer=ISSUER)


async def test_loopback_browser_returns_the_redirect() -> None:
    def open_browser(url: str) -> None:
        assert url == "https://as.example/authorize?x=1"

        def visit() -> None:
            assert httpx2.get(f"http://127.0.0.1:{port}/favicon.ico").status_code == 404
            response = httpx2.get(f"{browser.redirect_uri}?code=c&state=s")
            assert response.status_code == 200

        threading.Thread(target=visit).start()

    port = free_port()
    browser = LoopbackBrowser(port, open_browser=open_browser)
    assert browser.redirect_uri == f"http://127.0.0.1:{port}/callback"
    assert (
        await browser("https://as.example/authorize?x=1")
        == f"{browser.redirect_uri}?code=c&state=s"
    )


async def test_loopback_browser_times_out() -> None:
    browser = LoopbackBrowser(free_port(), timeout=0.1, open_browser=lambda url: None)
    with pytest.raises(AuthorizationError, match="timed out"):
        await browser("https://as.example/authorize")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_principals_are_distinct() -> None:
    tokens = [
        AccessToken("t", subject="a|b", client_id=""),
        AccessToken("t", subject="a", client_id="b|"),
        AccessToken("t", subject="", client_id=""),
        AccessToken("t"),
    ]
    assert len({t.principal for t in tokens}) == len(tokens)


async def test_session_is_deleted_with_authorization() -> None:
    deleted: list[str | None] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            deleted.append(request.headers.get("authorization"))
            return httpx2.Response(204)
        body: dict[str, Any] = msgspec.json.decode(request.content)
        if body["method"] != "initialize":
            return httpx2.Response(202)
        result: dict[str, Any] = {"protocolVersion": "2025-11-25", "capabilities": {}}
        answer = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        return httpx2.Response(200, json=answer, headers={"Mcp-Session-Id": "s"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        auth = httpx2.BasicAuth("user", "pass")
        transport = HttpTransport(RESOURCE, auth=auth, client=http)
        async with Client(transport, protocol_versions=["2025-11-25"]) as client:
            await client.discover()
    assert deleted == ["Basic " + base64.b64encode(b"user:pass").decode()]


@pytest.mark.parametrize("body", [{"access_token": None}, {"access_token": ""}, []])
async def test_malformed_token_response_is_an_error(body: object) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        match request.url.path:
            case "/mcp":
                return httpx2.Response(401, headers={"WWW-Authenticate": "Bearer"})
            case "/as/token":
                return httpx2.Response(200, json=body)
            case "/.well-known/oauth-authorization-server/as":
                metadata = {"issuer": ISSUER, "token_endpoint": f"{ISSUER}/token"}
                return httpx2.Response(200, json=metadata)
            case _:
                prm = {"resource": RESOURCE, "authorization_servers": [ISSUER]}
                return httpx2.Response(200, json=prm)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        oauth = OAuth(credentials={ISSUER: ClientCredentials("svc", "secret")}, client=http)
        with pytest.raises(AuthorizationError, match="no access token"):
            await http.post(RESOURCE, auth=oauth)


async def test_challenge_quotes_the_description() -> None:
    params = BODY["params"] | {"name": "admin"}
    headers = HEADERS | {"Mcp-Method": "tools/call", "Mcp-Name": "admin"}
    headers["Authorization"] = f"Bearer {token(scope='read')}"
    body = BODY | {"method": "tools/call", "params": params}
    async with http_client(world(AuthorizationServer())) as http:
        response = await http.post(RESOURCE, json=body, headers=headers)
    challenge = parse_challenge(response.headers["www-authenticate"])
    assert challenge["error_description"] == 'needs "admin"'
