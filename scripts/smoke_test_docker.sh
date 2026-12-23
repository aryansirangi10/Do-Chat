#!/usr/bin/env bash
set -euo pipefail

BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:8000}"
FRONTEND_URL="${FRONTEND_URL:-http://127.0.0.1:8501}"
COMPOSE_ENV_FILE="${COMPOSE_ENV_FILE:-}"
COMPOSE_ARGS=()
if [[ -n "${COMPOSE_ENV_FILE}" ]]; then
  COMPOSE_ARGS+=(--env-file "${COMPOSE_ENV_FILE}")
fi
CURL_FLAGS=(--noproxy '*')

echo "==> Checking Docker Compose service states"
docker compose "${COMPOSE_ARGS[@]}" ps

echo "==> Checking backend /health"
curl -sf "${CURL_FLAGS[@]}" "${BACKEND_URL}/health" | python3 -m json.tool

echo "==> Checking backend /ready"
if ! curl -sf "${CURL_FLAGS[@]}" "${BACKEND_URL}/ready" | python3 -m json.tool; then
  echo "INFO: /ready returned non-200 (expected 503 degraded if GOOGLE_API_KEY is unset):"
  curl -s "${CURL_FLAGS[@]}" "${BACKEND_URL}/ready" | python3 -m json.tool || true
fi

echo "==> Checking frontend /_stcore/health"
curl -sf "${CURL_FLAGS[@]}" "${FRONTEND_URL}/_stcore/health"
echo ""

echo "==> Checking auth fails closed (401 expected without Bearer token)"
STATUS=$(curl -s "${CURL_FLAGS[@]}" -o /dev/null -w "%{http_code}" "${BACKEND_URL}/api/v1/documents")
if [[ "${STATUS}" != "401" ]]; then
  echo "ERROR: Expected HTTP 401 on unauthenticated /api/v1/documents, got ${STATUS}" >&2
  exit 1
fi
echo "OK: HTTP 401 returned as expected"

echo "==> Registering temporary smoke-test user"
SMOKE_EMAIL="smoke_$(date +%s)@example.com"
SMOKE_PW="Sm0ke!Test#Pass99"
TOKEN=$(curl -sf "${CURL_FLAGS[@]}" -X POST "${BACKEND_URL}/api/v1/auth/register" \
  -H "Content-Type: application/json" \
  -d "{\"email\":\"${SMOKE_EMAIL}\",\"password\":\"${SMOKE_PW}\",\"display_name\":\"Smoke Tester\"}" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

echo "==> Verifying /api/v1/auth/me"
curl -sf "${CURL_FLAGS[@]}" "${BACKEND_URL}/api/v1/auth/me" -H "Authorization: Bearer ${TOKEN}" | python3 -m json.tool

echo "==> All deployment smoke tests passed!"
