"""Authentication endpoints: register, login, refresh rotation, logout, and profile."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status

from backend.app.core.security import AuthContext
from backend.app.dependencies.auth import (
    enforce_auth_rate_limit,
    get_auth_context,
    get_auth_service,
)
from backend.app.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    LogoutResponse,
    RefreshRequest,
    RegisterRequest,
    TokenPairResponse,
    UserProfileSchema,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services.auth_service import AuthService

router = APIRouter(
    prefix="/auth",
    tags=["auth"],
    responses={
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.post(
    "/register",
    response_model=TokenPairResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account and default workspace",
    dependencies=[Depends(enforce_auth_rate_limit)],
    responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def register(
    payload: RegisterRequest,
    service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    return service.register(
        email=payload.email,
        password=payload.password,
        display_name=payload.display_name,
        workspace_name=payload.workspace_name,
    )


@router.post(
    "/login",
    response_model=TokenPairResponse,
    summary="Authenticate and receive access + refresh token pair",
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def login(
    request: Request,
    payload: LoginRequest,
    service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    return service.login(
        email=payload.email,
        password=payload.password,
        client_ip=_client_ip(request),
    )


@router.post(
    "/refresh",
    response_model=TokenPairResponse,
    summary="Rotate refresh token and issue a fresh access token",
    dependencies=[Depends(enforce_auth_rate_limit)],
)
def refresh_tokens(
    payload: RefreshRequest,
    service: AuthService = Depends(get_auth_service),
) -> TokenPairResponse:
    return service.refresh(raw_refresh_token=payload.refresh_token)


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Revoke refresh token family on logout",
)
def logout(
    payload: LogoutRequest,
    service: AuthService = Depends(get_auth_service),
) -> LogoutResponse:
    service.logout(raw_refresh_token=payload.refresh_token)
    return LogoutResponse(logged_out=True)


@router.get(
    "/me",
    response_model=UserProfileSchema,
    summary="Get authenticated user profile and active workspace role",
)
def me(
    auth: AuthContext = Depends(get_auth_context),
    service: AuthService = Depends(get_auth_service),
) -> UserProfileSchema:
    return service.get_profile(auth=auth)
