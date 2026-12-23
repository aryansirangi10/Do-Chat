"""Typed HTTP & SSE client with single-shot refresh-token rotation and sanitized errors."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import httpx


class APIError(Exception):
    """Sanitized API error never containing tokens, passwords, or tracebacks."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        request_id: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.request_id = request_id
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class SSEEvent:
    event: str
    data: dict[str, Any]


def parse_sse_lines(lines: Iterator[str]) -> Iterator[SSEEvent]:
    """Parse SSE frames safely from a line iterator, tolerating partial or malformed events."""
    current_event = "message"
    data_lines: list[str] = []

    def _flush() -> SSEEvent | None:
        nonlocal current_event, data_lines
        if not data_lines:
            current_event = "message"
            return None
        raw_payload = "\n".join(data_lines).strip()
        evt_name = current_event
        current_event = "message"
        data_lines = []
        if not raw_payload:
            return None
        try:
            parsed = json.loads(raw_payload)
            if not isinstance(parsed, dict):
                parsed = {"value": parsed}
        except json.JSONDecodeError:
            parsed = {"raw": raw_payload, "malformed": True}
        return SSEEvent(event=evt_name, data=parsed)

    for line in lines:
        if line == "":
            evt = _flush()
            if evt is not None:
                yield evt
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip(" "))

    # Flush trailing frame if stream ended without blank separator line.
    trailing = _flush()
    if trailing is not None:
        yield trailing


def _parse_error_response(response: httpx.Response) -> APIError:
    status = response.status_code
    req_id = response.headers.get("X-Request-ID")
    try:
        body = response.json()
        if isinstance(body, dict):
            return APIError(
                status_code=status,
                error_code=str(body.get("error_code", f"HTTP_{status}")),
                message=str(body.get("message", "The request could not be completed.")),
                request_id=body.get("request_id") or req_id,
            )
    except ValueError:
        pass
    default_msg = {
        401: "Your session has expired or is invalid. Please sign in again.",
        403: "You do not have permission to perform this action.",
        404: "The requested resource was not found.",
        413: "The uploaded file or request exceeds the allowed size limit.",
        429: "Too many requests. Please wait a moment and try again.",
    }.get(status, "Unable to complete the request right now.")
    return APIError(
        status_code=status,
        error_code=f"HTTP_{status}",
        message=default_msg,
        request_id=req_id,
    )


class APIClient:
    """Thin httpx client handling Bearer JWT, X-Workspace-Id, and one-shot refresh rotation."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float = 30.0,
        stream_timeout_seconds: float = 120.0,
        get_access_token: Callable[[], str | None] | None = None,
        get_refresh_token: Callable[[], str | None] | None = None,
        get_workspace_id: Callable[[], str | None] | None = None,
        on_tokens_refreshed: Callable[[dict[str, Any]], None] | None = None,
        on_session_expired: Callable[[], None] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._stream_timeout = stream_timeout_seconds
        self._get_access_token = get_access_token or (lambda: None)
        self._get_refresh_token = get_refresh_token or (lambda: None)
        self._get_workspace_id = get_workspace_id or (lambda: None)
        self._on_tokens_refreshed = on_tokens_refreshed
        self._on_session_expired = on_session_expired
        self._external_client = http_client

    def _headers(self, *, authenticated: bool = True, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if authenticated:
            token = self._get_access_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"
            ws_id = self._get_workspace_id()
            if ws_id:
                headers["X-Workspace-Id"] = ws_id
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    def _try_refresh(self) -> bool:
        refresh_token = self._get_refresh_token()
        if not refresh_token:
            if self._on_session_expired:
                self._on_session_expired()
            return False
        try:
            client = self._external_client or httpx.Client(timeout=self._timeout)
            try:
                resp = client.post(
                    self._url("/api/v1/auth/refresh"),
                    json={"refresh_token": refresh_token},
                )
            finally:
                if self._external_client is None:
                    client.close()
            if resp.status_code == 200:
                payload = resp.json()
                if self._on_tokens_refreshed:
                    self._on_tokens_refreshed(payload)
                return True
        except httpx.HTTPError:
            pass
        if self._on_session_expired:
            self._on_session_expired()
        return False

    def request(
        self,
        method: str,
        path: str,
        *,
        authenticated: bool = True,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        _retry_on_401: bool = True,
    ) -> dict[str, Any]:
        client = self._external_client or httpx.Client(timeout=self._timeout)
        try:
            response = client.request(
                method,
                self._url(path),
                headers=self._headers(authenticated=authenticated),
                json=json_body,
                files=files,
            )
        except httpx.TimeoutException as exc:
            raise APIError(
                status_code=504,
                error_code="REQUEST_TIMEOUT",
                message="The server took too long to respond. Please try again.",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                status_code=503,
                error_code="BACKEND_UNREACHABLE",
                message="Unable to reach the DocChat API backend. Please verify it is running.",
            ) from exc
        finally:
            if self._external_client is None:
                client.close()

        if response.status_code == 401 and authenticated and _retry_on_401 and self._try_refresh():
            return self.request(
                method,
                path,
                authenticated=authenticated,
                json_body=json_body,
                files=files,
                _retry_on_401=False,
            )

        if response.status_code >= 400:
            raise _parse_error_response(response)

        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                status_code=502,
                error_code="INVALID_RESPONSE",
                message="Received an invalid response from the server.",
            ) from exc

    def stream_sse(
        self,
        path: str,
        *,
        json_body: dict[str, Any],
        _retry_on_401: bool = True,
    ) -> Iterator[SSEEvent]:
        client = self._external_client or httpx.Client(timeout=self._stream_timeout)
        try:
            with client.stream(
                "POST",
                self._url(path),
                headers=self._headers(authenticated=True, extra={"Accept": "text/event-stream"}),
                json=json_body,
            ) as response:
                if response.status_code == 401 and _retry_on_401 and self._try_refresh():
                    yield from self.stream_sse(path, json_body=json_body, _retry_on_401=False)
                    return
                if response.status_code >= 400:
                    response.read()
                    raise _parse_error_response(response)
                yield from parse_sse_lines(response.iter_lines())
        except APIError:
            raise
        except httpx.TimeoutException as exc:
            raise APIError(
                status_code=504,
                error_code="STREAM_TIMEOUT",
                message="The response stream timed out. Please retry.",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                status_code=503,
                error_code="STREAM_INTERRUPTED",
                message="The connection was interrupted before the verified answer finished.",
            ) from exc
        finally:
            if self._external_client is None:
                client.close()
