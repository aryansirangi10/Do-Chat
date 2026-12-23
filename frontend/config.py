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
    )
