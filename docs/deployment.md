# DocChat Deployment Guide

## 1. Local Docker Deployment

### Prerequisites
- Docker Desktop / Docker Engine with Compose v2 (`docker compose version`)
- At least 4 GB RAM available to Docker (for PostgreSQL + backend ML runtime + Streamlit)

### Quick Start
```bash
cd /Users/arya/gitdemo/dochat
cp .env.example .env

# Generate and set strong local secrets inside .env (never commit .env!):
#   POSTGRES_PASSWORD=<strong-random-password>
#   DOCHAT_AUTH_JWT_SECRET_KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(48))")
#   GOOGLE_API_KEY=<your-gemini-api-key>

docker compose up --build -d
```

### Verify Services
```bash
docker compose ps
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8501/_stcore/health
```

- **Frontend UI**: `http://127.0.0.1:8501`
- **Backend OpenAPI**: `http://127.0.0.1:8000/docs`
- **PostgreSQL**: internal network only (`postgres:5432`). To expose locally for `psql`/pytest, use:
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
  ```

### Logs, Restart & Safe Shutdown
```bash
docker compose logs -f backend frontend
docker compose restart backend
docker compose down           # preserves named volumes (DB + uploaded PDFs)
# WARNING: `docker compose down -v` deletes PostgreSQL data and uploads permanently!
```

---

## 2. Cloud Deployment Architecture

```text
Internet (HTTPS / TLS 1.3)
  └─► Load Balancer / Reverse Proxy (ACM / Let's Encrypt)
        ├─► Frontend Service (Streamlit container, port 8501)
        └─► Backend Service (FastAPI containers, port 8000)
              ├─► Managed PostgreSQL 16 + pgvector (private subnet, non-superuser NOBYPASSRLS role)
              ├─► Object Storage (S3 / GCS / Azure Blob via ObjectStorageProtocol)
              ├─► Secrets Manager (JWT secret, DB URL, GOOGLE_API_KEY)
              ├─► Redis (multi-worker rate limiting & login brute-force lockout)
              └─► Centralized Logs / Metrics (CloudWatch / Datadog / OpenTelemetry)
```

### Hosting Option Comparison (Qualitative — Verify Current Vendor Pricing)

| Option | Strengths | Trade-offs |
|---|---|---|
| **AWS ECS on Fargate** *(Recommended)* | Fine-grained VPC/private subnet isolation, IAM task roles, Secrets Manager native integration, horizontal autoscaling, smooth ALB HTTPS | More initial Terraform/IaC setup than PaaS |
| **AWS App Runner** | Minimal ops for stateless HTTP APIs, built-in TLS and autoscaling | Tighter networking/background-job/custom-sidecar constraints; SSE idle-timeout tuning required |
| **Render / Fly.io / Railway** | Fastest path for demos & small teams, simple Git-based deploys | Managed Postgres `pgvector` extensions, private networking, and compliance controls vary by tier |

---

## 3. Production Hardening Checklist

- [ ] **Database role**: Run API with a dedicated `NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE` role (never `postgres` superuser).
- [ ] **Backups & restore testing**: Automated daily PostgreSQL snapshots + point-in-time recovery (PITR); test full restore quarterly.
- [ ] **Migrations**: Run `alembic upgrade head` in a dedicated one-shot job before rolling out new backend replicas; never run migrations automatically inside every replica.
- [ ] **Secrets & JWT rotation**: Store `DOCHAT_AUTH_JWT_SECRET_KEY`, `DOCHAT_DB_URL`, and `GOOGLE_API_KEY` in a secrets manager; rotate JWT keys on schedule (upgrade to `RS256`/`EdDSA` + `kid` when scaling across services).
- [ ] **TLS & CORS**: Enforce HTTPS at ingress; set `DOCHAT_API_CORS_ORIGINS` strictly to exact HTTPS frontend origin(s).
- [ ] **Rate limiting**: Replace `InMemoryRateLimiter` / `LoginAttemptTracker` with Redis before scaling past 1 backend worker.
- [ ] **Object storage**: Replace `LocalFileObjectStorage` with S3/GCS behind `ObjectStorageProtocol` for multi-replica persistence.
- [ ] **Connection pooling**: Size `DOCHAT_DB_POOL_SIZE` + `MAX_OVERFLOW` against managed Postgres `max_connections` (or deploy PgBouncer).
- [ ] **Observability**: Ship JSON stdout logs to centralized log aggregation (sensitive keys are automatically redacted as `"[REDACTED]"`).
- [ ] **Rollback procedure**: Keep previous container image tags in GHCR; roll back app tag before running any schema downgrade (avoid destructive downgrades on live data).
- [ ] **Security scanning**: Run Trivy / Dependabot regularly and patch `HIGH`/`CRITICAL` OS & Python CVEs promptly.
