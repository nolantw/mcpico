"""The client the MCP conformance suite drives against its scenario servers.

Built only from MCPico's public API. The suite appends the server URL and names the
scenario in ``MCP_CONFORMANCE_SCENARIO``; ``MCP_CONFORMANCE_CONTEXT`` carries
scenario data such as tool calls to make or pre-registered credentials.

usage: python tests/conformance/client.py URL
"""

import asyncio
import json
import os
import sys
from typing import Any, cast

import httpx2

from mcpico import Client, MCPError
from mcpico.auth.client import AuthorizationError, ClientCredentials, OAuth
from mcpico.http import HttpTransport
from mcpico.types import ElicitRequest, ElicitResult, ElicitValue, JSONObject

# The Client ID Metadata Document URL the suite's authorization servers recognise.
CLIENT_METADATA_URL = "https://conformance-test.local/client-metadata.json"
REDIRECT_URI = "http://localhost:3000/callback"


def sample(schema: JSONObject) -> Any:
    """A value of the type a (flat) schema asks for."""
    kind = schema.get("type")
    if "enum" in schema:
        return cast(list[Any], schema["enum"])[0]
    if kind == "object":
        properties = cast(dict[str, JSONObject], schema.get("properties") or {})
        required = cast(list[str], schema.get("required") or [])
        return {name: sample(properties.get(name, {})) for name in required}
    samples: dict[str, Any] = {"integer": 1, "number": 1, "boolean": True, "array": []}
    return samples.get(str(kind), "test")


def answer(request: ElicitRequest) -> ElicitResult:
    content = cast(dict[str, ElicitValue], sample(request.requested_schema or {}))
    return ElicitResult(action="accept", content=content)


def oauth(context: dict[str, Any], http: httpx2.AsyncClient) -> OAuth:
    credentials: dict[str, ClientCredentials] = {}
    if "client_id" in context and "issuer" in context:
        credentials[context["issuer"]] = ClientCredentials(
            context["client_id"], context.get("client_secret")
        )

    async def authorize(url: str) -> str:
        # The suite's authorization server approves at once and redirects back.
        response = await http.get(url, follow_redirects=False)
        return response.headers["location"]

    return OAuth(
        authorize=authorize,
        redirect_uri=REDIRECT_URI,
        credentials=credentials,
        client_metadata_url=CLIENT_METADATA_URL,
        client=http,
    )


async def run(url: str, scenario: str, context: dict[str, Any]) -> None:
    async with httpx2.AsyncClient() as http:
        auth = oauth(context, http) if scenario.startswith("auth/") else None
        transport = HttpTransport(url, auth=auth, client=http)
        async with Client(transport, elicitation=answer) as client:
            await client.discover()
            tools = await client.list_tools()
            listed = [{"name": t.name, "arguments": sample(t.input_schema)} for t in tools]
            requested = cast(list[dict[str, Any]] | None, context.get("toolCalls"))
            calls = requested if requested is not None else listed
            for call in calls:
                try:
                    arguments = cast(JSONObject, call.get("arguments", {}))
                    await client.call_tool(call["name"], arguments)
                except MCPError as exc:
                    print(f"{call['name']}: {exc}", file=sys.stderr)
            if scenario == "http-standard-headers":
                for resource in (await client.list_resources())[:1]:
                    await client.read_resource(resource.uri)
                for prompt in (await client.list_prompts())[:1]:
                    await client.get_prompt(prompt.name)


def main() -> None:
    scenario = os.environ.get("MCP_CONFORMANCE_SCENARIO", "")
    context = cast(dict[str, Any], json.loads(os.environ.get("MCP_CONFORMANCE_CONTEXT") or "{}"))
    try:
        asyncio.run(run(sys.argv[1], scenario, context))
    except (MCPError, AuthorizationError, httpx2.HTTPError) as exc:
        print(f"{scenario}: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
