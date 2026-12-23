"""Workspace and RBAC membership API wrapper."""

from __future__ import annotations

from typing import Any

from frontend.api.client import APIClient


class WorkspacesAPI:
    def __init__(self, client: APIClient) -> None:
        self._client = client

    def list_workspaces(self) -> dict[str, Any]:
        return self._client.request("GET", "/api/v1/workspaces")

    def create_workspace(self, *, name: str) -> dict[str, Any]:
        return self._client.request("POST", "/api/v1/workspaces", json_body={"name": name.strip()})

    def list_members(self, *, workspace_id: str) -> dict[str, Any]:
        return self._client.request("GET", f"/api/v1/workspaces/{workspace_id}/members")

    def add_member(self, *, workspace_id: str, email: str, role: str) -> dict[str, Any]:
        return self._client.request(
            "POST",
            f"/api/v1/workspaces/{workspace_id}/members",
            json_body={"email": email.strip(), "role": role},
        )

    def update_member_role(self, *, workspace_id: str, user_id: str, role: str) -> dict[str, Any]:
        return self._client.request(
            "PATCH",
            f"/api/v1/workspaces/{workspace_id}/members/{user_id}",
            json_body={"role": role},
        )

    def remove_member(self, *, workspace_id: str, user_id: str) -> dict[str, Any]:
        return self._client.request(
            "DELETE",
            f"/api/v1/workspaces/{workspace_id}/members/{user_id}",
        )
