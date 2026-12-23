"""Unit tests verifying strict production config fail-fast safety guards."""

from __future__ import annotations

import pytest

from backend.app.core.config import (
    APIConfig,
    AuthConfig,
    DatabaseConfig,
    validate_production_settings,
)
from backend.app.core.exceptions import ConfigurationError


def test_production_rejects_dev_header_wildcard_cors_and_placeholder_secret() -> None:
    db_ok = DatabaseConfig(enabled=True)
    auth_ok = AuthConfig(enabled=True, jwt_secret_key="s" * 48)

    with pytest.raises(ConfigurationError):
        validate_production_settings(
            APIConfig(environment="production", allow_dev_workspace_header=True),
            auth_ok,
            db_ok,
        )

    with pytest.raises(ConfigurationError):
        validate_production_settings(
            APIConfig(environment="production", cors_origins=["*"], cors_allow_credentials=True),
            auth_ok,
            db_ok,
        )

    with pytest.raises(ConfigurationError):
        validate_production_settings(
            APIConfig(environment="production", strict_production_validation=True),
            AuthConfig(enabled=True, jwt_secret_key="replace_with_at_least_32_random_characters"),
            db_ok,
        )

    with pytest.raises(ConfigurationError):
        validate_production_settings(
            APIConfig(environment="production", strict_production_validation=True),
            auth_ok,
            DatabaseConfig(enabled=False),
        )

    # Valid production configuration passes cleanly.
    validate_production_settings(
        APIConfig(
            environment="production",
            strict_production_validation=True,
            cors_origins=["https://dochat.example.com"],
        ),
        auth_ok,
        db_ok,
    )
