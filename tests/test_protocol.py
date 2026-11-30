"""Unit and property tests for the wire-level building blocks."""

from __future__ import annotations

import time
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mcpico import jsonrpc
from mcpico._headers import HeaderParam, decode_value, encode_value, header_params, matches
from mcpico._schema import MAX_SCHEMA_DEPTH, SchemaError, Validator
from mcpico._state import StateSigner
from mcpico._uri_template import UriTemplate
from mcpico.errors import INVALID_REQUEST, PARSE_ERROR, MCPError

# --- Header encoding ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        ("us-west1", "us-west1"),
        ("Hello, 世界", "=?base64?SGVsbG8sIOS4lueVjA==?="),
        (" padded ", "=?base64?IHBhZGRlZCA=?="),
        ("line\nbreak", "=?base64?bGluZQpicmVhaw==?="),
        (True, "true"),
        (False, "false"),
        (42, "42"),
    ],
)
def test_encode_value(value: str | int | bool, encoded: str) -> None:
    assert encode_value(value) == encoded


def test_encode_value_escapes_sentinel_lookalikes() -> None:
    assert decode_value(encode_value("=?base64?abc?=")) == "=?base64?abc?="


def test_encode_value_rejects_unsafe_integers() -> None:
    with pytest.raises(ValueError, match="safe"):
        encode_value(2**53)


def test_decode_value_rejects_malformed() -> None:
    with pytest.raises(ValueError, match="Base64"):
        decode_value("=?base64?!!!?=")
    with pytest.raises(ValueError, match="invalid characters"):
        decode_value("bad\x00value")


@given(st.text())
def test_header_round_trip(text: str) -> None:
    encoded = encode_value(text)
    assert encoded.isascii()
    assert decode_value(encoded) == text


def test_header_params_collects_nested_properties() -> None:
    schema = {
        "type": "object",
        "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "opts": {
                "type": "object",
                "properties": {"dry": {"type": "boolean", "x-mcp-header": "Dry-Run"}},
            },
        },
    }
    params = header_params(schema)
    assert params == [
        HeaderParam("Region", ("region",), "string"),
        HeaderParam("Dry-Run", ("opts", "dry"), "boolean"),
    ]
    assert params[1].header == "Mcp-Param-Dry-Run"
    assert params[1].lookup({"opts": {"dry": True}}) is True
    assert params[1].lookup({"opts": None}) is None


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"a": {"type": "array", "x-mcp-header": "A"}}},
        {"properties": {"a": {"type": "string", "x-mcp-header": "bad name"}}},
        {"properties": {"a": {"type": "string", "x-mcp-header": "newline\n"}}},
        {
            "properties": {
                "a": {"type": "string", "x-mcp-header": "Same"},
                "b": {"type": "string", "x-mcp-header": "same"},
            }
        },
        {"anyOf": [{"properties": {"a": {"type": "string", "x-mcp-header": "A"}}}]},
    ],
)
def test_header_params_rejects_invalid(schema: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="x-mcp-header"):
        header_params(schema)


def test_matches() -> None:
    integer = HeaderParam("N", ("n",), "integer")
    assert matches(integer, "42", 42)
    assert matches(integer, "42", 42.0)
    assert not matches(integer, "42", True)
    assert not matches(integer, "x", 42)
    boolean = HeaderParam("B", ("b",), "boolean")
    assert matches(boolean, "false", False)
    assert not matches(boolean, "False", False)
    assert not matches(HeaderParam("S", ("s",), "string"), "1", 1)


# --- JSON-RPC -------------------------------------------------------------------------

json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-(2**53), 2**53) | st.text(),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=12,
)
params = st.dictionaries(st.text(), json_values, max_size=4)
ids = st.integers(-(2**53), 2**53) | st.text()


@given(ids, st.text(min_size=1), params)
def test_request_round_trip(id: int | str, method: str, body: dict[str, Any]) -> None:
    message = jsonrpc.Request(id, method, body)
    assert jsonrpc.decode(jsonrpc.encode(message)) == message


@given(st.text(min_size=1), params)
def test_notification_round_trip(method: str, body: dict[str, Any]) -> None:
    message = jsonrpc.Notification(method, body)
    assert jsonrpc.decode(jsonrpc.encode(message)) == message


def test_error_response_round_trip() -> None:
    message = jsonrpc.Response(7, error=MCPError(-32602, "bad", {"uri": "x"}))
    decoded = jsonrpc.decode(jsonrpc.encode(message))
    assert isinstance(decoded, jsonrpc.Response)
    assert decoded.error is not None
    assert (decoded.error.code, decoded.error.data) == (-32602, {"uri": "x"})


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("{", PARSE_ERROR),
        ("[]", INVALID_REQUEST),
        ('{"jsonrpc": "1.0", "id": 1, "method": "x"}', INVALID_REQUEST),
        ('{"jsonrpc": "2.0", "id": true, "method": "x"}', INVALID_REQUEST),
        ('{"jsonrpc": "2.0", "id": 1, "method": "x", "params": []}', INVALID_REQUEST),
    ],
)
def test_decode_rejects(raw: str, code: int) -> None:
    with pytest.raises(MCPError) as info:
        jsonrpc.decode(raw)
    assert info.value.code == code


# --- Request state --------------------------------------------------------------------

PARAMS = {"name": "greet", "arguments": {"x": 1}, "_meta": {"progressToken": 1}}


def test_state_round_trip_ignores_volatile_params() -> None:
    signer = StateSigner()
    state = signer.dump("tools/call", PARAMS, "alice", {"a": {"action": "accept"}})
    retry: dict[str, Any] = {
        **PARAMS,
        "_meta": {},
        "inputResponses": {"b": {}},
        "requestState": state,
    }
    assert signer.load(state, "tools/call", retry, "alice") == {"a": {"action": "accept"}}


@pytest.mark.parametrize(
    ("method", "params", "principal", "message"),
    [
        ("tools/call", PARAMS, "mallory", "principal"),
        ("tools/call", {**PARAMS, "arguments": {"x": 2}}, "alice", "this request"),
        ("prompts/get", PARAMS, "alice", "this request"),
    ],
)
def test_state_rejects_misuse(
    method: str, params: dict[str, Any], principal: str, message: str
) -> None:
    signer = StateSigner()
    state = signer.dump("tools/call", PARAMS, "alice", {})
    with pytest.raises(ValueError, match=message):
        signer.load(state, method, params, principal)


def test_state_rejects_tampering_and_foreign_keys() -> None:
    signer = StateSigner()
    state = signer.dump("tools/call", PARAMS, None, {})
    body, sig = state.split(".")
    with pytest.raises(ValueError, match="verification"):
        signer.load(f"{body[:-2]}AA.{sig}", "tools/call", PARAMS, None)
    with pytest.raises(ValueError, match="verification"):
        StateSigner().load(state, "tools/call", PARAMS, None)
    with pytest.raises(ValueError, match="malformed"):
        signer.load("garbage", "tools/call", PARAMS, None)


def test_state_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    signer = StateSigner(ttl=10)
    state = signer.dump("tools/call", PARAMS, None, {})
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 11)
    with pytest.raises(ValueError, match="expired"):
        signer.load(state, "tools/call", PARAMS, None)


# --- JSON Schema ----------------------------------------------------------------------


def test_validator_reports_paths() -> None:
    validator = Validator({"type": "object", "properties": {"n": {"type": "integer"}}})
    assert validator.is_valid({"n": 1})
    [error] = validator.errors({"n": "x"})
    assert error.startswith("/n: ")


def test_validator_never_fetches_remote_refs() -> None:
    with pytest.raises(SchemaError):
        Validator({"$ref": "https://example.com/schema.json"})


def test_validator_bounds_depth() -> None:
    schema: dict[str, Any] = {}
    for _ in range(MAX_SCHEMA_DEPTH + 1):
        schema = {"items": schema}
    with pytest.raises(SchemaError):
        Validator(schema)


# --- URI templates --------------------------------------------------------------------


def test_uri_template_match() -> None:
    template = UriTemplate("users://{uid}/files/{+path}")
    assert template.is_template
    assert template.variables == ["uid", "path"]
    assert template.match("users://7/files/a/b.txt") == {"uid": "7", "path": "a/b.txt"}
    assert template.match("users://7/x/files/a") is None
    assert template.match("users:///files/a") is None


def test_uri_template_escapes_literals() -> None:
    template = UriTemplate("a.b://{x}")
    assert template.match("a.b://1") == {"x": "1"}
    assert template.match("aXb://1") is None
    assert not UriTemplate("file:///x").is_template


@pytest.mark.parametrize("template", ["x://{1a}", "x://a}b/{c}", "x://{a}/{a}", "x://{a"])
def test_uri_template_rejects_malformed(template: str) -> None:
    with pytest.raises(ValueError, match="URI template"):
        UriTemplate(template)
