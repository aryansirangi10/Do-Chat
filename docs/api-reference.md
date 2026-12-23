# API Reference

DocChat exposes a versioned REST + SSE API under `/api/v1` (plus `/health` and `/ready`). Interactive OpenAPI documentation is served at `/docs` (Swagger UI) and `/redoc` (ReDoc).

## Endpoints

### Health & Readiness (`backend/app/api/v1/health.py`)

| Method | Path | Auth | Status | Description |
|---|---|---|---|---|
| `GET` | `/health` | None | `200` | Liveness probe returning `status`, `service`, and `version` (`0.8.0`). |
| `GET` | `/ready` | None | `200` / `503` | Readiness probe checking DB connectivity, vector store mode, workflow, auth provider, and `GOOGLE_API_KEY`. Returns `503 degraded` in production when DB is unreachable or `GOOGLE_API_KEY` is missing. |

### Authentication (`backend/app/api/v1/auth.py`)

| Method | Path | Auth | Status | Description |
|---|---|---|---|---|
| `POST` | `/api/v1/auth/register` | None (rate-limited) | `201` | Register user + default workspace + owner membership; returns `TokenPairResponse`. |
| `POST` | `/api/v1/auth/login` | None (rate-limited + lockout) | `200` | Authenticate with Argon2id; returns `TokenPairResponse`. |
| `POST` | `/api/v1/auth/refresh` | Refresh token (rate-limited) | `200` | Rotate refresh token & issue new access token. Reuse of rotated token revokes entire family. |
| `POST` | `/api/v1/auth/logout` | Refresh token | `200` | Revoke refresh token family (`{"logged_out": true}`). |
| `GET` | `/api/v1/auth/me` | Bearer JWT | `200` | Return authenticated user profile and active workspace context. |

### Workspaces & RBAC (`backend/app/api/v1/workspaces.py`)

| Method | Path | Permission | Status | Description |
|---|---|---|---|---|
| `POST` | `/api/v1/workspaces` | Authenticated | `201` | Create workspace (caller becomes `owner`). |
| `GET` | `/api/v1/workspaces` | Authenticated | `200` | List workspaces caller belongs to. |
| `GET` | `/api/v1/workspaces/{workspace_id}/members` | `member:list` | `200` | List members (owner/admin). |
| `POST` | `/api/v1/workspaces/{workspace_id}/members` | `member:manage` | `201` | Add existing user by email with role. |
| `PATCH` | `/api/v1/workspaces/{workspace_id}/members/{user_id}` | `member:manage` | `200` | Update member role (privilege-escalation guarded). |
| `DELETE` | `/api/v1/workspaces/{workspace_id}/members/{user_id}` | `member:manage` | `200` | Remove member from workspace. |

### Documents (`backend/app/api/v1/documents.py`)

| Method | Path | Permission | Status | Description |
|---|---|---|---|---|
| `POST` | `/api/v1/documents/upload` | `document:write` | `201` | Multipart PDF upload (`file`); validates, chunks, embeds, stores PDF, and saves metadata. Returns `deduplicated: true` on workspace SHA-256 match. |
| `GET` | `/api/v1/documents` | `document:read` | `200` | List workspace documents. |
| `GET` | `/api/v1/documents/{document_id}` | `document:read` | `200` | Retrieve metadata for one workspace document. |
| `DELETE` | `/api/v1/documents/{document_id}` | `document:delete` | `200` | Delete vectors/chunks, DB row, and stored PDF object. |

### Chat, SSE Streaming & Analysis (`backend/app/api/v1/chat.py`)

| Method | Path | Permission | Status | Description |
|---|---|---|---|---|
| `POST` | `/api/v1/chat` | `chat:query` | `200` | Grounded Agentic RAG QA returning answer, verified citations, fallback flag, and optional trace. |
| `POST` | `/api/v1/chat/stream` | `chat:query` | `200` (SSE) | Emits `progress` node events, then verified `citations`, `answer`, and `done` (or sanitized `error` + `done`). Never leaks unverified draft tokens. |
| `POST` | `/api/v1/chat/compare` | `chat:query` | `200` | Compare 2+ workspace PDFs by `aspect`. |
| `POST` | `/api/v1/chat/summarize` | `chat:query` | `200` | Summarize selected workspace PDFs with optional `focus`. |

### Conversations (`backend/app/api/v1/conversations.py`)

| Method | Path | Permission | Status | Description |
|---|---|---|---|---|
| `GET` | `/api/v1/conversations` | `conversation:read` | `200` | List workspace conversations with message counts and summary flags. |
| `GET` | `/api/v1/conversations/{conversation_id}` | `conversation:read` | `200` | Get full message history and rolling summary. |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | `conversation:delete` | `200` | Delete conversation and cascaded messages. |

## Standard Error Response

All domain, validation, and unexpected errors return sanitized JSON with zero stack traces or internal SQL details:

```json
{
  "error_code": "DOCUMENT_NOT_FOUND",
  "message": "The requested document was not found.",
  "request_id": "7f06bf6d-6d46-4852-aa55-369f428cc11e"
}
```

Status mapping: `400` (PDF/validation/weak password), `401` (unauthenticated/expired JWT), `403` (missing RBAC permission), `404` (not found in workspace), `409` (conflict), `413` (upload/body too large), `422` (schema validation), `429` (rate limit with `Retry-After`), `500` (sanitized DB/internal error).

## Quick `curl` Examples

```bash
# Always bypass shell proxies for loopback if HTTP_PROXY is set
curl --noproxy '*' http://127.0.0.1:8000/health

# Upload a PDF
curl --noproxy '*' -X POST http://127.0.0.1:8000/api/v1/documents/upload \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -F "file=@sample.pdf;type=application/pdf"

# Stream SSE chat events
curl --noproxy '*' -N -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the key security requirements?"}'
```
