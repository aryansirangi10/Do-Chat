"""Unit tests for Argon2id password hashing, JWT validation, RBAC matrix, and log redaction."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from backend.app.core.auth_security import (
    Argon2PasswordHasher,
    JWTService,
    WeakPasswordError,
    generate_refresh_token,
    hash_refresh_token,
    validate_password_strength,
)
from backend.app.core.config import AuthConfig
from backend.app.core.exceptions import AuthorizationError, ConfigurationError, ForbiddenError
from backend.app.core.logging import JsonFormatter
from backend.app.core.rbac import (
    Permission,
    assert_permission,
    can_manage_role_assignment,
    has_permission,
)

TEST_SECRET = "s" * 48


def _auth_cfg(**overrides) -> AuthConfig:
    defaults = {
        "enabled": True,
        "jwt_secret_key": TEST_SECRET,
        "jwt_algorithm": "HS256",
        "jwt_issuer": "dochat-test-iss",
        "jwt_audience": "dochat-test-aud",
        "access_token_ttl_minutes": 15,
    }
    defaults.update(overrides)
    return AuthConfig(**defaults)


def test_password_strength_and_argon2id_hashing() -> None:
    validate_password_strength("Str0ng!Pass#2026")
    for weak in ("short1!", "alllowercase123!", "ALLUPPERCASE123!", "NoDigitsHere!!!!", "NoSymbolsHere123"):
        with pytest.raises(WeakPasswordError):
            validate_password_strength(weak)

    hasher = Argon2PasswordHasher()
    hashed = hasher.hash("Str0ng!Pass#2026")
    assert hashed.startswith("$argon2id$")
    assert "Str0ng!Pass#2026" not in hashed
    assert hasher.verify("Str0ng!Pass#2026", hashed) is True
    assert hasher.verify("Wrong!Pass#2026", hashed) is False
    assert hasher.needs_rehash(hashed) is False


def test_jwt_requires_strong_secret_and_validates_all_claims() -> None:
    with pytest.raises(ConfigurationError):
        JWTService(AuthConfig(enabled=True, jwt_secret_key="too-short"))

    service = JWTService(_auth_cfg())
    token, jti, expires_at = service.create_access_token(
        user_id="user_1",
        workspace_id="ws_1",
        role="member",
    )
    claims = service.decode_access_token(token)
    assert claims.user_id == "user_1"
    assert claims.workspace_id == "ws_1"
    assert claims.role == "member"
    assert claims.jti == jti
    assert claims.expires_at >= datetime.now(tz=UTC) - timedelta(seconds=2)
    assert expires_at > claims.issued_at

    # Expired token
    expired_token, _, _ = service.create_access_token(
        user_id="user_1",
        workspace_id="ws_1",
        role="member",
        now=datetime.now(tz=UTC) - timedelta(minutes=30),
        ttl_override=timedelta(minutes=5),
    )
    with pytest.raises(AuthorizationError) as exc_exp:
        service.decode_access_token(expired_token)
    assert exc_exp.value.code == "TOKEN_EXPIRED"

    # Invalid signature
    other_service = JWTService(_auth_cfg(jwt_secret_key="x" * 48))
    with pytest.raises(AuthorizationError) as exc_sig:
        other_service.decode_access_token(token)
    assert exc_sig.value.code == "TOKEN_INVALID"

    # Wrong issuer
    wrong_iss = JWTService(_auth_cfg(jwt_issuer="evil-issuer"))
    with pytest.raises(AuthorizationError) as exc_iss:
        wrong_iss.decode_access_token(token)
    assert exc_iss.value.code == "TOKEN_INVALID_ISSUER"

    # Wrong audience
    wrong_aud = JWTService(_auth_cfg(jwt_audience="other-app"))
    with pytest.raises(AuthorizationError) as exc_aud:
        wrong_aud.decode_access_token(token)
    assert exc_aud.value.code == "TOKEN_INVALID_AUDIENCE"

    # alg=none attack must be rejected unconditionally
    unsigned = jwt.encode(
        {
            "sub": "attacker",
            "wid": "ws_1",
            "role": "owner",
            "iss": "dochat-test-iss",
            "aud": "dochat-test-aud",
            "iat": int(datetime.now(tz=UTC).timestamp()),
            "exp": int((datetime.now(tz=UTC) + timedelta(minutes=5)).timestamp()),
            "jti": "fake",
        },
        "",
        algorithm="none",
    )
    with pytest.raises(AuthorizationError):
        service.decode_access_token(unsigned)


def test_refresh_token_generation_and_hashing() -> None:
    t1 = generate_refresh_token()
    t2 = generate_refresh_token()
    assert t1 != t2
    assert len(t1) >= 48
    h1 = hash_refresh_token(t1)
    assert h1 == hash_refresh_token(t1)
    assert len(h1) == 64
    assert t1 not in h1


def test_rbac_permission_matrix_and_escalation_guards() -> None:
    assert has_permission(frozenset({"owner"}), Permission.WORKSPACE_DELETE)
    assert has_permission(frozenset({"admin"}), Permission.DOCUMENT_DELETE)
    assert not has_permission(frozenset({"admin"}), Permission.WORKSPACE_DELETE)
    assert has_permission(frozenset({"member"}), Permission.DOCUMENT_WRITE)
    assert has_permission(frozenset({"member"}), Permission.CHAT_QUERY)
    assert not has_permission(frozenset({"member"}), Permission.DOCUMENT_DELETE)
    assert not has_permission(frozenset({"member"}), Permission.MEMBER_MANAGE)
    assert has_permission(frozenset({"viewer"}), Permission.DOCUMENT_READ)
    assert has_permission(frozenset({"viewer"}), Permission.CONVERSATION_READ)
    assert not has_permission(frozenset({"viewer"}), Permission.DOCUMENT_WRITE)
    assert not has_permission(frozenset({"viewer"}), Permission.CHAT_QUERY)

    with pytest.raises(ForbiddenError):
        assert_permission(frozenset({"viewer"}), Permission.DOCUMENT_DELETE)

    # Admin cannot grant owner or modify/remove owners.
    assert can_manage_role_assignment(actor_role="admin", target_current_role="member", new_role="viewer")
    assert not can_manage_role_assignment(actor_role="admin", target_current_role="member", new_role="owner")
    assert not can_manage_role_assignment(actor_role="admin", target_current_role="owner", new_role="member")
    assert not can_manage_role_assignment(actor_role="admin", target_current_role="owner", new_role=None)
    assert can_manage_role_assignment(actor_role="owner", target_current_role="admin", new_role="owner")


def test_json_logger_redacts_sensitive_fields() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="dochat.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="auth event",
        args=(),
        exc_info=None,
    )
    record.password = "SuperSecret123!"
    record.access_token = "eyJhbGciOi..."
    record.refresh_token = "opaque_rt_value"
    record.api_key = "AIzaSECRET"
    record.user_id = "u_123"

    parsed = json.loads(formatter.format(record))
    assert parsed["password"] == "[REDACTED]"
    assert parsed["access_token"] == "[REDACTED]"
    assert parsed["refresh_token"] == "[REDACTED]"
    assert parsed["api_key"] == "[REDACTED]"
    assert parsed["user_id"] == "u_123"
