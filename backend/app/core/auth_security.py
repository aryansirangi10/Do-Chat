"""Cryptographic auth primitives: Argon2id hashing, strict JWT validation, CSPRNG refresh tokens, lockout."""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from backend.app.core.config import AuthConfig
from backend.app.core.exceptions import AuthorizationError, ConfigurationError, DoChatError
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

_HAS_UPPER = re.compile(r"[A-Z]")
_HAS_LOWER = re.compile(r"[a-z]")
_HAS_DIGIT = re.compile(r"\d")
_HAS_SYMBOL = re.compile(r"[^A-Za-z0-9]")


class WeakPasswordError(DoChatError):
    default_code = "WEAK_PASSWORD"
    default_public_message = "Password does not meet security requirements."


def validate_password_strength(password: str, *, min_length: int = 12, max_length: int = 128) -> None:
    """Enforce strong password policy and upper bound against DoS hashing cost."""
    if not password or len(password) < min_length:
        raise WeakPasswordError(
            "Password too short.",
            public_message=f"Password must be at least {min_length} characters long.",
        )
    if len(password) > max_length:
        raise WeakPasswordError(
            "Password exceeds maximum length.",
            public_message=f"Password must be at most {max_length} characters long.",
        )
    missing = []
    if not _HAS_UPPER.search(password):
        missing.append("uppercase letter")
    if not _HAS_LOWER.search(password):
        missing.append("lowercase letter")
    if not _HAS_DIGIT.search(password):
        missing.append("number")
    if not _HAS_SYMBOL.search(password):
        missing.append("special character")
    if missing:
        raise WeakPasswordError(
            "Password missing complexity classes.",
            public_message=f"Password must include at least one {', '.join(missing)}.",
        )


class Argon2PasswordHasher:
    """Argon2id password hasher (OWASP recommended parameters via argon2-cffi)."""

    def __init__(self) -> None:
        self._hasher = PasswordHasher(
            time_cost=3,
            memory_cost=65536,  # 64 MiB
            parallelism=4,
            hash_len=32,
            salt_len=16,
        )
        # Dummy hash used on unknown-account login attempts to equalize timing.
        self._dummy_hash = self._hasher.hash("Dummy!Timing#Guard99")

    def hash(self, password: str) -> str:
        return self._hasher.hash(password)

    def verify(self, password: str, password_hash: str) -> bool:
        try:
            return bool(self._hasher.verify(password_hash, password))
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def verify_dummy(self, password: str) -> None:
        """Perform a constant-work Argon2id verification when account does not exist."""
        self.verify(password, self._dummy_hash)

    def needs_rehash(self, password_hash: str) -> bool:
        try:
            return bool(self._hasher.check_needs_rehash(password_hash))
        except InvalidHashError:
            return True


@dataclass(frozen=True, slots=True)
class AccessTokenClaims:
    """Validated claims extracted from a verified JWT access token."""

    user_id: str
    workspace_id: str
    role: str
    jti: str
    issued_at: datetime
    expires_at: datetime


class JWTService:
    """Strict HS256/384/512 JWT issuer & verifier with explicit algorithm allowlisting."""

    _ALLOWED_ALGORITHMS = frozenset({"HS256", "HS384", "HS512"})

    def __init__(self, config: AuthConfig) -> None:
        if config.jwt_algorithm not in self._ALLOWED_ALGORITHMS:
            raise ConfigurationError(
                f"Unsupported JWT algorithm: {config.jwt_algorithm}",
                public_message="Server authentication configuration is invalid.",
            )
        secret = (config.jwt_secret_key or "").strip()
        if len(secret) < 32:
            raise ConfigurationError(
                "DOCHAT_AUTH_JWT_SECRET_KEY must be at least 32 characters long.",
                public_message="Server authentication secret is not properly configured.",
            )
        self._secret = secret
        self._algorithm = config.jwt_algorithm
        self._issuer = config.jwt_issuer
        self._audience = config.jwt_audience
        self._ttl = timedelta(minutes=config.access_token_ttl_minutes)

    def create_access_token(
        self,
        *,
        user_id: str,
        workspace_id: str,
        role: str,
        now: datetime | None = None,
        ttl_override: timedelta | None = None,
    ) -> tuple[str, str, datetime]:
        """Issue a signed JWT access token with sub, iss, aud, iat, exp, jti, wid, role."""
        issued = now or datetime.now(tz=UTC)
        expires = issued + (ttl_override if ttl_override is not None else self._ttl)
        jti = str(uuid.uuid4())
        payload = {
            "sub": user_id,
            "wid": workspace_id,
            "role": role,
            "iss": self._issuer,
            "aud": self._audience,
            "iat": int(issued.timestamp()),
            "exp": int(expires.timestamp()),
            "jti": jti,
        }
        token = jwt.encode(payload, self._secret, algorithm=self._algorithm)
        return token, jti, expires

    def decode_access_token(self, token: str) -> AccessTokenClaims:
        """Strictly validate signature, algorithm allowlist, issuer, audience, exp, and claims."""
        if not token or not token.strip():
            raise AuthorizationError(
                "Empty access token.",
                public_message="Authentication token is required.",
                code="TOKEN_MISSING",
            )
        try:
            # Explicit server-side allowlist prevents alg=none and algorithm confusion attacks.
            payload = jwt.decode(
                token,
                self._secret,
                algorithms=[self._algorithm],
                issuer=self._issuer,
                audience=self._audience,
                options={"require": ["sub", "iss", "aud", "iat", "exp", "jti", "wid"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise AuthorizationError(
                "Access token expired.",
                public_message="Authentication token has expired.",
                code="TOKEN_EXPIRED",
            ) from exc
        except jwt.InvalidIssuerError as exc:
            raise AuthorizationError(
                "Access token issuer mismatch.",
                public_message="Invalid authentication token.",
                code="TOKEN_INVALID_ISSUER",
            ) from exc
        except jwt.InvalidAudienceError as exc:
            raise AuthorizationError(
                "Access token audience mismatch.",
                public_message="Invalid authentication token.",
                code="TOKEN_INVALID_AUDIENCE",
            ) from exc
        except jwt.PyJWTError as exc:
            raise AuthorizationError(
                f"JWT validation failed ({type(exc).__name__}).",
                public_message="Invalid authentication token.",
                code="TOKEN_INVALID",
            ) from exc

        return AccessTokenClaims(
            user_id=str(payload["sub"]),
            workspace_id=str(payload["wid"]),
            role=str(payload.get("role", "")),
            jti=str(payload["jti"]),
            issued_at=datetime.fromtimestamp(int(payload["iat"]), tz=UTC),
            expires_at=datetime.fromtimestamp(int(payload["exp"]), tz=UTC),
        )


def generate_refresh_token() -> str:
    """Generate a cryptographically secure 384-bit URL-safe opaque refresh token."""
    return secrets.token_urlsafe(48)


def hash_refresh_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of *raw_token* (only hash is stored in DB)."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class LoginAttemptTracker:
    """In-memory brute-force lockout tracker (swap for Redis in multi-worker production)."""

    def __init__(self, *, max_attempts: int = 5, lockout_seconds: int = 300) -> None:
        self._max_attempts = max_attempts
        self._lockout_seconds = lockout_seconds
        self._failures: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def is_locked(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            entry = self._failures.get(key)
            if entry is None:
                return False, 0
            count, locked_until = entry
            if locked_until > now:
                return True, max(1, int(locked_until - now) + 1)
            if count >= self._max_attempts and locked_until <= now:
                del self._failures[key]
            return False, 0

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            count, _ = self._failures.get(key, (0, 0.0))
            count += 1
            locked_until = now + self._lockout_seconds if count >= self._max_attempts else 0.0
            self._failures[key] = (count, locked_until)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
