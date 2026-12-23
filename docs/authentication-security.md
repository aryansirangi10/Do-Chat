# Authentication, Authorization & Security Design

DocChat implements defense-in-depth security across authentication, multi-tenant authorization, API hardening, container runtime, and untrusted-document handling.

## Authentication Lifecycle

```mermaid
sequenceDiagram
    participant C as Client (Streamlit / API)
    participant A as FastAPI (/api/v1/auth)
    participant DB as PostgreSQL

    C->>A: POST /auth/register (email, password, display_name)
    A->>DB: Hash password with Argon2id; create User + Workspace + Owner Membership + RefreshToken(hash, family_id)
    A-->>C: 201 {access_token (15m), refresh_token (7d)}

    C->>A: POST /api/v1/documents (Authorization: Bearer access_token)
    A->>A: Verify signature, explicit algorithm allowlist, iss, aud, exp, jti
    A->>DB: Verify WorkspaceMembership & RBAC permission + set RLS GUC
    A-->>C: 200/201 Workspace-scoped response

    C->>A: POST /auth/refresh (refresh_token)
    A->>DB: SHA-256 lookup; detect reuse -> revoke entire family_id if already rotated!
    A->>DB: Mark old token replaced; issue new rotated token in same family_id
    A-->>C: 200 {new access_token, new refresh_token}

    C->>A: POST /auth/logout (refresh_token)
    A->>DB: Revoke refresh token family
    A-->>C: 200 {logged_out: true}
```

## Security Controls Implemented

| Domain | Implementation |
|---|---|
| **Password hashing** | Argon2id via `argon2-cffi` (`backend/app/core/auth_security.py`), password policy `min_length=12`, `max_length=128`. Plaintext passwords are never stored or logged. |
| **JWT validation** | PyJWT with explicit algorithm allowlist (`HS256`/`HS384`/`HS512`, default `HS256`). Validates signature, `sub`, `iss`, `aud`, `iat`, `exp`, and `jti`. Never trusts token-supplied `alg`. |
| **Refresh-token rotation** | Only SHA-256 hex digest of CSPRNG tokens is stored in `refresh_tokens`. Reusing a previously rotated token revokes the entire `family_id`. |
| **Production fail-closed config** | `validate_production_settings()` rejects `allow_dev_workspace_header=true`, wildcard CORS with credentials, missing/placeholder/`<32`-char JWT secrets, and disabled DB when `strict_production_validation=true`. |
| **Anti-enumeration & brute-force** | Generic auth error messages; dedicated auth rate limit (`10 req / 60s`) and lockout (`5` failed attempts → `300s`). |
| **Security headers** | `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`. |
| **Upload & PDF safety** | Streaming bounded body reads (`max_pdf_size_bytes=25 MB`), max `500` pages, magic-byte PDF verification, encrypted PDF rejection, path-traversal-safe filename sanitization, `0600` file storage mode. |
| **Prompt-injection defense** | Retrieved PDF text is wrapped as untrusted reference content; system prompts forbid following document-embedded instructions; grounding & citation validation run before streaming answer text. |
| **Frontend XSS safety** | Dynamic content rendered with safe Streamlit APIs without unsafe HTML injection. |
| **Log redaction** | Structured JSON logging (`core/logging.py`) omits API keys, passwords, tokens, and raw PDF contents; error responses expose only sanitized codes and `request_id`. |
| **Container hardening** | Multi-stage `python:3.12-slim` builds, non-root UIDs (`10001` backend, `10002` frontend), `read_only: true` root filesystems, bounded `tmpfs`, `cap_drop: [ALL]`, `no-new-privileges:true`, loopback-only host port bindings, internal-only Postgres network, unused base-image `/usr/local` `pip`/`ensurepip` stripped in Stage 10. |

## RBAC Permission Matrix (`backend/app/core/rbac.py`)

| Permission | `owner` | `admin` | `member` | `viewer` |
|---|:---:|:---:|:---:|:---:|
| `workspace:manage` | ✓ | — | — | — |
| `workspace:delete` | ✓ | — | — | — |
| `member:list` | ✓ | ✓ | — | — |
| `member:manage` | ✓ | ✓* | — | — |
| `document:read` | ✓ | ✓ | ✓ | ✓ |
| `document:write` | ✓ | ✓ | ✓ | — |
| `document:delete` | ✓ | ✓ | — | — |
| `chat:query` | ✓ | ✓ | ✓ | — |
| `conversation:read` | ✓ | ✓ | ✓ | ✓ |
| `conversation:delete` | ✓ | ✓ | ✓ | — |

*\*`can_manage_role_assignment()` prevents privilege escalation: `admin` cannot grant `owner` or modify/remove an `owner`.*

## Known Security Limitations

1. **Streamlit token storage**: Access and refresh tokens reside in Streamlit server-side `st.session_state` (not hardened `HttpOnly; Secure; SameSite` browser cookies with CSRF double-submit). Suitable for prototypes/internal tools; use an auth-gateway/BFF cookie architecture for public SaaS.
2. **In-memory rate limiting & lockout**: `InMemoryRateLimiter` and `LoginAttemptTracker` are per-process. Horizontal scaling (>1 backend replica) requires Redis-backed shared counters.
3. **Symmetric JWT signing (`HS256`)**: Sufficient for a single monolith API. Switch to asymmetric `RS256`/`EdDSA` with `kid` key rotation if adding separate consumer microservices.
4. **Remaining container CVEs**: See `README.md` / Trivy scan report for exact unfixed Debian `13.8` (`libxml2` `CVE-2026-6653`) and `pillow==13.0.0` (`CVE-2026-137940`) findings.
