"""Pydantic schemas for authentication, tokens, user profile, and workspace RBAC."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
RoleLiteral = Literal["owner", "admin", "member", "viewer"]


def _normalize_email(value: str) -> str:
    cleaned = value.strip().lower()
    if len(cleaned) > 320 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320, examples=["alice@example.com"])
    password: str = Field(min_length=1, max_length=128, repr=False)
    display_name: str = Field(min_length=1, max_length=120, examples=["Alice Chen"])
    workspace_name: str | None = Field(default=None, min_length=1, max_length=120, examples=["Acme Security"])

    _check_email = field_validator("email")(_normalize_email)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320, examples=["alice@example.com"])
    password: str = Field(min_length=1, max_length=128, repr=False)

    _check_email = field_validator("email")(_normalize_email)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=16, max_length=512, repr=False)


class LogoutRequest(BaseModel):
    refresh_token: str = Field(min_length=16, max_length=512, repr=False)


class UserProfileSchema(BaseModel):
    user_id: str
    email: str
    display_name: str
    active_workspace_id: str
    active_role: str
    is_active: bool = True
    created_at: datetime | None = None


class TokenPairResponse(BaseModel):
    """Access + refresh token pair returned on register, login, and refresh."""

    access_token: str = Field(repr=False)
    refresh_token: str = Field(repr=False)
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds.")
    user: UserProfileSchema


class LogoutResponse(BaseModel):
    logged_out: bool = True


class CreateWorkspaceRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120, examples=["Engineering KB"])


class WorkspaceSchema(BaseModel):
    workspace_id: str
    name: str
    role: str
    created_at: datetime


class WorkspaceListResponse(BaseModel):
    workspaces: list[WorkspaceSchema]
    total: int = Field(ge=0)


class MemberSchema(BaseModel):
    workspace_id: str
    user_id: str
    email: str
    display_name: str
    role: RoleLiteral
    created_at: datetime


class MemberListResponse(BaseModel):
    members: list[MemberSchema]
    total: int = Field(ge=0)


class AddMemberRequest(BaseModel):
    email: str = Field(min_length=5, max_length=320, examples=["bob@example.com"])
    role: RoleLiteral = Field(default="member")

    _check_email = field_validator("email")(_normalize_email)


class UpdateMemberRoleRequest(BaseModel):
    role: RoleLiteral
