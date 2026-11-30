"""Integrity-protected ``requestState`` for multi round-trip requests.

The state is an HMAC-SHA256-signed payload binding the originating method, a digest of
its parameters, the authenticated principal and an expiry time, so it cannot be
tampered with, replayed by another principal, or reused on a different request.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time

import msgspec

from .jsonrpc import JSONObject

# Parameters that change between rounds and therefore are not part of the request identity.
_VOLATILE = frozenset({"_meta", "inputResponses", "requestState"})


class _Payload(msgspec.Struct, frozen=True):
    method: str
    digest: str
    principal: str | None
    expires: float
    responses: JSONObject


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def request_digest(method: str, params: JSONObject) -> str:
    stable = {k: v for k, v in params.items() if k not in _VOLATILE}
    encoded = msgspec.json.encode([method, stable], order="sorted")
    return _b64(hashlib.sha256(encoded).digest())


class StateSigner:
    def __init__(self, secret: bytes | None = None, ttl: float = 600.0) -> None:
        if secret is not None and not secret:
            raise ValueError("state_secret must not be empty")
        if ttl <= 0:
            raise ValueError("state_ttl must be positive")
        self._secret = secret if secret is not None else secrets.token_bytes(32)
        self._ttl = ttl

    def _sign(self, body: bytes) -> bytes:
        return hmac.new(self._secret, body, hashlib.sha256).digest()

    def dump(
        self, method: str, params: JSONObject, principal: str | None, responses: JSONObject
    ) -> str:
        payload = _Payload(
            method, request_digest(method, params), principal, time.time() + self._ttl, responses
        )
        body = msgspec.json.encode(payload)
        return f"{_b64(body)}.{_b64(self._sign(body))}"

    def load(
        self, state: str, method: str, params: JSONObject, principal: str | None
    ) -> JSONObject:
        """Verify ``state`` and return the input responses it carries.

        Raises :class:`ValueError` when the state is forged, expired or misapplied.
        """
        try:
            body_part, sig_part = state.split(".")
            body, sig = _unb64(body_part), _unb64(sig_part)
        except ValueError:
            raise ValueError("malformed requestState") from None
        if not hmac.compare_digest(sig, self._sign(body)):
            raise ValueError("requestState failed verification")
        payload = msgspec.json.decode(body, type=_Payload)
        if payload.expires < time.time():
            raise ValueError("requestState has expired")
        if payload.principal != principal:
            raise ValueError("requestState belongs to a different principal")
        if payload.method != method or payload.digest != request_digest(method, params):
            raise ValueError("requestState does not belong to this request")
        return payload.responses
