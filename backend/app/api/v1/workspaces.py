"""Workspace creation and RBAC-protected membership management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from backend.app.core.security import AuthContext
from backend.app.dependencies.auth import (
    enforce_rate_limit,
    get_auth_context,
    get_workspace_service,
)
from backend.app.repositories.auth_protocols import StoredMembership
from backend.app.schemas.auth import (
    AddMemberRequest,
    CreateWorkspaceRequest,
    MemberListResponse,
    MemberSchema,
    UpdateMemberRoleRequest,
    WorkspaceListResponse,
    WorkspaceSchema,
)
from backend.app.schemas.common import DeleteResponse, ErrorResponse
from backend.app.services.auth_service import WorkspaceService

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)


def _to_member_schema(mem: StoredMembership) -> MemberSchema:
    return MemberSchema(
        workspace_id=mem.workspace_id,
        user_id=mem.user_id,
        email=mem.user_email,
        display_name=mem.user_display_name,
        role=mem.role,  # type: ignore[arg-type]
        created_at=mem.created_at,
    )


@router.post(
    "",
    response_model=WorkspaceSchema,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new workspace (caller becomes owner)",
)
def create_workspace(
    payload: CreateWorkspaceRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceSchema:
    ws, mem = service.create_workspace(name=payload.name, auth=auth)
    return WorkspaceSchema(
        workspace_id=ws.workspace_id,
        name=ws.name,
        role=mem.role,
        created_at=ws.created_at,
    )


@router.get("", response_model=WorkspaceListResponse, summary="List caller's workspaces")
def list_workspaces(
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceListResponse:
    memberships = service.list_user_workspaces(auth=auth)
    items = [
        WorkspaceSchema(
            workspace_id=m.workspace_id,
            name=m.workspace_name,
            role=m.role,
            created_at=m.created_at,
        )
        for m in memberships
    ]
    return WorkspaceListResponse(workspaces=items, total=len(items))


@router.get(
    "/{workspace_id}/members",
    response_model=MemberListResponse,
    summary="List members of a workspace (owner/admin only)",
)
def list_members(
    workspace_id: str,
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> MemberListResponse:
    members = service.list_members(workspace_id=workspace_id, auth=auth)
    return MemberListResponse(
        members=[_to_member_schema(m) for m in members],
        total=len(members),
    )


@router.post(
    "/{workspace_id}/members",
    response_model=MemberSchema,
    status_code=status.HTTP_201_CREATED,
    summary="Add an existing user to a workspace with a role",
    responses={409: {"model": ErrorResponse}},
)
def add_member(
    workspace_id: str,
    payload: AddMemberRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> MemberSchema:
    membership = service.add_member(
        workspace_id=workspace_id,
        email=payload.email,
        role=payload.role,
        auth=auth,
    )
    return _to_member_schema(membership)


@router.patch(
    "/{workspace_id}/members/{user_id}",
    response_model=MemberSchema,
    summary="Update a workspace member's role",
    responses={409: {"model": ErrorResponse}},
)
def update_member_role(
    workspace_id: str,
    user_id: str,
    payload: UpdateMemberRoleRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> MemberSchema:
    membership = service.update_member_role(
        workspace_id=workspace_id,
        target_user_id=user_id,
        new_role=payload.role,
        auth=auth,
    )
    return _to_member_schema(membership)


@router.delete(
    "/{workspace_id}/members/{user_id}",
    response_model=DeleteResponse,
    summary="Remove a member from a workspace",
    responses={409: {"model": ErrorResponse}},
)
def remove_member(
    workspace_id: str,
    user_id: str,
    auth: AuthContext = Depends(get_auth_context),
    service: WorkspaceService = Depends(get_workspace_service),
) -> DeleteResponse:
    service.remove_member(
        workspace_id=workspace_id,
        target_user_id=user_id,
        auth=auth,
    )
    return DeleteResponse(deleted=True, resource_id=user_id)
