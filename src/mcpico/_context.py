"""Per-request context passed to server handlers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import msgspec

from ._schema import Validator
from .auth import AccessToken
from .errors import MissingCapabilityError
from .types import ClientCapabilities, ElicitRequest, ElicitResult, Implementation, InputRequest

type JSONObject = dict[str, Any]
type RequestId = str | int
type SendNotification = Callable[[str, JSONObject], Awaitable[None]]

# Requests that may answer with an InputRequiredResult.
INPUT_METHODS = frozenset({"tools/call", "resources/read", "prompts/get"})


class InputRequired(Exception):
    """Raised to end the current round and ask the client for more input."""

    def __init__(self, requests: dict[str, InputRequest]) -> None:
        super().__init__("input required")
        self.requests = requests


class Context:
    """Information about the current request and ways to interact with the client.

    Declare a parameter annotated with ``Context`` on a tool, resource or prompt
    function to receive it. It is never part of the tool's input schema.
    """

    def __init__(
        self,
        *,
        request_id: RequestId,
        method: str,
        meta: JSONObject,
        protocol_version: str,
        client_capabilities: ClientCapabilities,
        client_info: Implementation | None,
        access_token: AccessToken | None,
        input_responses: JSONObject,
        send: SendNotification,
    ) -> None:
        self.request_id = request_id
        self.method = method
        self.meta = meta
        self.protocol_version = protocol_version
        self.client_capabilities = client_capabilities
        self.client_info = client_info
        self.access_token = access_token
        self._responses = input_responses
        self._send = send
        self._progress: float | None = None
        self._elicit_count = 0
        self._done = False

    @property
    def progress_token(self) -> str | int | None:
        token = self.meta.get("progressToken")
        return token if isinstance(token, str | int) and not isinstance(token, bool) else None

    async def report_progress(
        self, progress: float, total: float | None = None, message: str | None = None
    ) -> None:
        """Send a progress notification. Does nothing if the client did not ask for progress.

        ``progress`` must increase with every call.
        """
        token = self.progress_token
        if token is None or self._done:
            return
        if self._progress is not None and progress <= self._progress:
            raise ValueError(f"progress must increase (was {self._progress}, got {progress})")
        self._progress = progress
        params: JSONObject = {"progressToken": token, "progress": progress}
        if total is not None:
            params["total"] = total
        if message is not None:
            params["message"] = message
        await self._send("notifications/progress", params)

    def elicit(self, message: str, schema: JSONObject, *, key: str | None = None) -> ElicitResult:
        """Ask the user to fill in a form described by a flat JSON Schema object.

        Elicitation is stateless: the first time this runs, the request ends with an
        ``InputRequiredResult``; the client asks the user and retries, and on the retry
        the handler runs again from the top and this call returns the user's answer.
        Handlers must therefore be deterministic up to their ``elicit`` calls, and keys
        (auto-assigned by call order unless given) must identify the same question.
        """
        return self._elicit(ElicitRequest(message=message, requested_schema=schema), key)

    def elicit_url(self, message: str, url: str, *, key: str | None = None) -> ElicitResult:
        """Ask the user to complete an out-of-band interaction at ``url``.

        Use this, never a form, for sensitive data such as credentials or payments.
        """
        return self._elicit(ElicitRequest(message=message, mode="url", url=url), key)

    def _elicit(self, request: ElicitRequest, key: str | None) -> ElicitResult:
        if self.method not in INPUT_METHODS:
            raise RuntimeError(f"elicitation is not available during {self.method!r}")
        if key is None:
            key = f"elicit-{self._elicit_count}"
            self._elicit_count += 1
        if key in self._responses:
            try:
                result = msgspec.convert(self._responses[key], ElicitResult)
            except msgspec.ValidationError:
                result = None
            schema = request.requested_schema
            if result is not None and (
                result.action != "accept"
                or schema is None
                or Validator(schema).is_valid(result.content or {})
            ):
                return result
            del self._responses[key]  # malformed or off-schema answer: ask again
        self._require_elicitation(request.mode)
        raise InputRequired({key: InputRequest.elicit(request)})

    def _require_elicitation(self, mode: str) -> None:
        cap = self.client_capabilities.elicitation
        supported = cap is not None and (
            cap.url is not None if mode == "url" else cap.form is not None or cap.url is None
        )
        if not supported:
            raise MissingCapabilityError(
                f"client does not support {mode} mode elicitation",
                {"requiredCapabilities": {"elicitation": {mode: {}}}},
            )
