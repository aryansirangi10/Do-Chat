"""Authentication API wrapper."""

from __future__ import annotations

from typing import Any

from frontend.api.client import APIClient


class AuthAPI:
    def __init__(self, client: APIClient) -> None:
        self._client = client

    def register(
        self,
        *,
        email: str,
        password: str,
        display_name: str,
        workspace_name: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "email": email.strip(),
            "password": password,
            "display_name": display_name.strip(),
        }
        if workspace_name and workspace_name.strip():
            payload["workspace_name"] = workspace_name.strip()
        return self._client.request("POST", "/api/v1/auth/register", authenticated=False, json_body=payload)

    def login(self, *, email: str, password: str) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/auth/login",
            authenticated=False,
            json_body={"email": email.strip(), "password": password},
        )

    def refresh(self, *, refresh_token: str) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/auth/refresh",
            authenticated=False,
            json_body={"refresh_token": refresh_token},
            _retry_on_401=False,
        )

    def logout(self, *, refresh_token: str) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/auth/logout",
            authenticated=False,
            json_body={"refresh_token": refresh_token},
            _retry_on_401=False,
        )

    def me(self) -> dict[str, Any]:
        return self._client.request("GET", "/api/v1/auth/me", authenticated=True)

    def health(self) -> dict[str, Any]:
        return self._client.request("GET", "/health", authenticated=False)

    def ready(self) -> dict[str, Any]:
        return self._client.request("GET", "/ready", authenticated=False)
