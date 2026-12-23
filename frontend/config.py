"""Environment-driven frontend configuration (never stores secrets or keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FrontendConfig:
    api_base_url: str = "http://127.0.0.1:8000"
    request_timeout_seconds: float = 30.0
    stream_timeout_seconds: float = 120.0
    max_upload_mb: int = 25
    app_title: str = "DocChat"
    app_tagline: str = "Enterprise Agentic RAG Knowledge Intelligence"
    local_no_login: bool = False
    local_auto_email: str = ""
    local_auto_password: str = ""


def _parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_frontend_config() -> FrontendConfig:
    base_url = os.getenv("DOCHAT_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    max_mb_raw = os.getenv("DOCHAT_FRONTEND_MAX_UPLOAD_MB", "25")
    try:
        max_mb = max(1, int(max_mb_raw))
    except ValueError:
        max_mb = 25
    return FrontendConfig(
        api_base_url=base_url,
        max_upload_mb=max_mb,
        local_no_login=_parse_bool(os.getenv("DOCHAT_FRONTEND_NO_LOGIN")),
        local_auto_email=os.getenv("DOCHAT_FRONTEND_LOCAL_EMAIL", "").strip(),
        local_auto_password=os.getenv("DOCHAT_FRONTEND_LOCAL_PASSWORD", ""),
    )
