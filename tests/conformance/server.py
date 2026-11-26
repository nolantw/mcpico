"""The server the MCP conformance suite tests: the fixtures its server scenarios call.

Built only from MCPico's public API. Fixtures for deprecated features (sampling, roots)
are deliberately absent; see ``baseline.yml``.

usage: python tests/conformance/server.py [PORT]
"""

import asyncio
import base64
import json
import sys
from typing import Any

from mcpico import Context, Server
from mcpico.types import (
    AudioContent,
    EmbeddedResource,
    ImageContent,
    PromptMessage,
    PromptReference,
    ResourceContents,
    ResourceTemplateReference,
    TextContent,
)

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42"
    "mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
)
WAV = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA="

server = Server("mcpico-conformance", "1.0")


def one_field(name: str, kind: str = "string") -> dict[str, Any]:
    return {"type": "object", "properties": {name: {"type": kind}}, "required": [name]}


# --- Tools ----------------------------------------------------------------------------


@server.tool
def test_simple_text() -> str:
    """Return text."""
    return "This is a simple text response for testing."


@server.tool
def test_image_content() -> ImageContent:
    """Return an image."""
    return ImageContent(data=PNG, mime_type="image/png")


@server.tool
def test_audio_content() -> AudioContent:
    """Return audio."""
    return AudioContent(data=WAV, mime_type="audio/wav")


@server.tool
def test_embedded_resource() -> EmbeddedResource:
    """Return an embedded resource."""
    return EmbeddedResource(
        resource=ResourceContents(
            uri="test://embedded-resource",
            mime_type="text/plain",
            text="This is an embedded resource content.",
        )
    )


@server.tool
def test_multiple_content_types() -> list[TextContent | ImageContent | EmbeddedResource]:
    """Return text, an image and an embedded resource."""
    return [
        TextContent(text="Multiple content types test:"),
        ImageContent(data=PNG, mime_type="image/png"),
        EmbeddedResource(
            resource=ResourceContents(
                uri="test://mixed-content-resource",
                mime_type="application/json",
                text='{"test":"data","value":123}',
            )
        ),
    ]


@server.tool
def test_error_handling() -> str:
    """Fail."""
    raise RuntimeError("This tool intentionally returns an error for testing")


@server.tool
async def test_tool_with_progress(ctx: Context) -> str:
    """Report progress three times."""
    for step in (0, 50, 100):
        await ctx.report_progress(step, 100)
        await asyncio.sleep(0.05)
    return "Progress complete"


def json_schema_2020_12_tool(**arguments: Any) -> str:
    return "ok"


server.add_tool(
    json_schema_2020_12_tool,
    description="Tool with JSON Schema 2020-12 features",
    input_schema={
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "$defs": {
            "address": {
                "$anchor": "addressDef",
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
            }
        },
        "properties": {
            "name": {"type": "string"},
            "address": {"$ref": "#/$defs/address"},
            "contactMethod": {"type": "string", "enum": ["phone", "email"]},
            "phone": {"type": "string"},
            "email": {"type": "string"},
        },
        "allOf": [{"anyOf": [{"required": ["phone"]}, {"required": ["email"]}]}],
        "if": {"properties": {"contactMethod": {"const": "phone"}}, "required": ["contactMethod"]},
        "then": {"required": ["phone"]},
        "else": {"required": ["email"]},
        "additionalProperties": False,
    },
)


def mirror_region(region: str, query: str = "") -> str:
    return f"region={region}"


server.add_tool(
    mirror_region,
    name="test_headers",
    description="Mirror the region parameter into an Mcp-Param header",
    input_schema={
        "type": "object",
        "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "query": {"type": "string"},
        },
        "required": ["region"],
    },
)


@server.tool
def test_input_required_result_elicitation(ctx: Context) -> str:
    """Ask for the user's name."""
    answer = ctx.elicit("What is your name?", one_field("name"), key="user_name")
    return f"Hello, {(answer.content or {}).get('name')}!"


@server.tool
def test_input_required_result_request_state(ctx: Context) -> str:
    """Ask for confirmation; the answer comes back with the signed request state."""
    ctx.elicit("Please confirm", one_field("ok", "boolean"), key="confirm")
    return "state-ok"


@server.tool
def test_input_required_result_multi_round(ctx: Context) -> str:
    """Ask two questions in two rounds."""
    name = ctx.elicit("Step 1: What is your name?", one_field("name"), key="step1")
    color = ctx.elicit("Step 2: What is your favorite color?", one_field("color"), key="step2")
    return f"{(name.content or {}).get('name')} likes {(color.content or {}).get('color')}"


@server.tool
def test_input_required_result_tampered_state(ctx: Context) -> str:
    """Ask for confirmation; tampered request state is rejected."""
    ctx.elicit("Please confirm", one_field("ok", "boolean"), key="confirm")
    return "confirmed"


@server.tool
def test_input_required_result_capabilities(ctx: Context) -> str:
    """Ask for input only by elicitation, which the client must have declared."""
    ctx.elicit("What is your name?", one_field("name"), key="user_name")
    return "done"


# Diagnostic hooks of the server-stateless scenario.


@server.tool
def test_missing_capability(ctx: Context) -> str:
    """Need elicitation, which the calling client does not declare."""
    ctx.elicit("Continue?", one_field("ok", "boolean"), key="continue")
    return "continued"


@server.tool
def test_streaming_elicitation(ctx: Context) -> str:
    """Ask for input; the question must arrive as a result, never as a request."""
    ctx.elicit("Continue?", one_field("ok", "boolean"), key="continue")
    return "continued"


@server.tool
def test_logging_tool() -> str:
    """Do work that a logging server would log; MCPico sends no log messages."""
    return "done"


def changing_tool() -> str:
    """A tool that comes and goes."""
    return "added"


@server.tool
def test_trigger_tool_change() -> str:
    """Change the tool list."""
    if server.get_tool("changing_tool") is None:
        server.add_tool(changing_tool)
    else:
        server.remove_tool("changing_tool")
    return "tools changed"


def changing_prompt() -> str:
    """A prompt that comes and goes."""
    return "added"


@server.tool
def test_trigger_prompt_change() -> str:
    """Change the prompt list."""
    try:
        server.remove_prompt("changing_prompt")
    except KeyError:
        server.add_prompt(changing_prompt)
    return "prompts changed"


# --- Resources ------------------------------------------------------------------------


@server.resource(
    "test://static-text", name="static-text", description="Static text", mime_type="text/plain"
)
def static_text() -> str:
    return "This is the content of the static text resource."


@server.resource(
    "test://static-binary", name="static-binary", description="Static PNG", mime_type="image/png"
)
def static_binary() -> bytes:
    return base64.b64decode(PNG)


@server.resource(
    "test://template/{id}/data",
    name="template",
    description="Templated data",
    mime_type="application/json",
)
def template(id: str) -> str:
    return json.dumps({"id": id, "templateTest": True, "data": f"Data for ID: {id}"})


# --- Prompts and completion -----------------------------------------------------------


@server.prompt
def test_simple_prompt() -> str:
    """A prompt without arguments."""
    return "This is a simple prompt for testing."


@server.prompt
def test_prompt_with_arguments(arg1: str, arg2: str) -> str:
    """A prompt with two arguments."""
    return f"Prompt with arguments: arg1='{arg1}', arg2='{arg2}'"


@server.prompt
def test_prompt_with_embedded_resource(resourceUri: str) -> list[PromptMessage]:
    """A prompt embedding a resource."""
    resource = ResourceContents(
        uri=resourceUri, mime_type="text/plain", text="Embedded resource content for testing."
    )
    return [
        PromptMessage(role="user", content=EmbeddedResource(resource=resource)),
        PromptMessage(
            role="user", content=TextContent(text="Please process the embedded resource above.")
        ),
    ]


@server.prompt
def test_prompt_with_image() -> list[PromptMessage]:
    """A prompt with an image."""
    return [
        PromptMessage(role="user", content=ImageContent(data=PNG, mime_type="image/png")),
        PromptMessage(role="user", content=TextContent(text="Please analyze the image above.")),
    ]


@server.prompt
def test_input_required_result_prompt(ctx: Context) -> str:
    """A prompt that first asks the user for context."""
    answer = ctx.elicit(
        "What context should the prompt use?", one_field("context"), key="user_context"
    )
    return f"Context: {(answer.content or {}).get('context')}"


@server.completion
def complete(
    ref: PromptReference | ResourceTemplateReference,
    argument: str,
    value: str,
    context: dict[str, str],
) -> list[str]:
    return [v for v in ("hello", "help", "world") if v.startswith(value)]


if __name__ == "__main__":
    server.run("http", host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 3001)
