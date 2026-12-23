"""Typed, environment-driven configuration for the RAG pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGConfig(BaseSettings):
    """Configuration values for PDF ingestion, retrieval, reranking, and context building.

    All thresholds and model names are configurable via environment variables prefixed
    with ``DOCHAT_`` so nothing is hardcoded without evaluation.
    """

    model_config = SettingsConfigDict(
        env_prefix="DOCHAT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PDF validation & extraction
    max_pdf_size_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=500, gt=0)
    extract_tables: bool = Field(default=True)
    enable_ocr_fallback: bool = Field(default=True)
    ocr_language: str = Field(default="eng")
    ocr_dpi: int = Field(default=200, ge=72, le=600)
    min_chars_before_ocr: int = Field(default=25, ge=0)

    # Chunking
    chunking_strategy: Literal["recursive", "semantic"] = Field(default="recursive")
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=200, ge=0)
    min_chunk_length: int = Field(default=40, ge=1)
    semantic_similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    semantic_breakpoint_percentile: float = Field(default=90.0, gt=0.0, lt=100.0)

    # Embeddings & vector store
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_device: str = Field(default="cpu")
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    normalize_embeddings: bool = Field(default=True)
    vector_store_backend: Literal["faiss", "pgvector"] = Field(default="faiss")
    faiss_index_dir: Path = Field(default=Path("data/faiss_index"))

    # Retrieval, fusion & deduplication
    dense_top_k: int = Field(default=20, ge=1, le=200)
    bm25_top_k: int = Field(default=20, ge=1, le=200)
    hybrid_top_k: int = Field(default=10, ge=1, le=100)
    final_top_k: int = Field(default=5, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    dense_weight: float = Field(default=0.6, ge=0.0)
    bm25_weight: float = Field(default=0.4, ge=0.0)
    min_score_threshold: float | None = Field(default=None)
    enable_deduplication: bool = Field(default=True)
    near_duplicate_jaccard_threshold: float = Field(default=0.85, gt=0.0, le=1.0)

    # Reranking
    enable_reranking: bool = Field(default=True)
    reranker_model_name: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker_device: str = Field(default="cpu")
    reranker_batch_size: int = Field(default=16, ge=1, le=256)
    reranker_score_threshold: float | None = Field(default=None)

    # Context construction
    max_context_tokens: int = Field(default=3000, ge=128, le=128000)
    tokenizer_encoding: str = Field(default="cl100k_base")
    reserve_chunk_overhead_tokens: int = Field(default=24, ge=0)

    # Logging
    log_level: str = Field(default="INFO")
    log_format: Literal["json", "text"] = Field(default="json")

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        return value

    @field_validator("bm25_weight")
    @classmethod
    def validate_weights(cls, value: float, info) -> float:
        dense_weight = info.data.get("dense_weight", 0.0)
        if dense_weight == 0.0 and value == 0.0:
            raise ValueError("At least one of dense_weight or bm25_weight must be > 0")
        return value


@lru_cache(maxsize=1)
def get_rag_config() -> RAGConfig:
    """Return a cached RAGConfig instance loaded from environment."""
    return RAGConfig()


class AgentConfig(BaseSettings):
    """Configuration for the Stage 3 LangGraph Agent workflow, Gemini LLM, and memory."""

    model_config = SettingsConfigDict(
        env_prefix="DOCHAT_AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini model settings (API key read from GOOGLE_API_KEY or DOCHAT_AGENT_GOOGLE_API_KEY)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    google_api_key: str | None = Field(default=None, repr=False)

    # Retry & recursion safeguards
    max_retrieval_retries: int = Field(default=2, ge=0, le=5)
    max_generation_retries: int = Field(default=1, ge=0, le=3)
    min_relevant_chunks: int = Field(default=1, ge=1, le=20)
    # Optional score floor; defaults to None until empirically calibrated in Stage 8.
    min_relevance_score: float | None = Field(default=None)

    # Validation toggles
    enable_grounding_validation: bool = Field(default=True)
    enable_citation_validation: bool = Field(default=True)
    require_citations_for_answers: bool = Field(default=True)

    # Multi-PDF comparison
    compare_per_doc_top_k: int = Field(default=3, ge=1, le=10)

    # Conversation memory & summarization
    memory_max_messages: int = Field(default=8, ge=2, le=100)
    memory_keep_recent: int = Field(default=4, ge=1, le=50)
    memory_max_chars: int = Field(default=6000, ge=500, le=100_000)

    # Input bounds
    max_question_chars: int = Field(default=4000, ge=100, le=32_000)

    @field_validator("memory_keep_recent")
    @classmethod
    def validate_keep_recent(cls, value: int, info) -> int:
        max_messages = info.data.get("memory_max_messages", 8)
        if value >= max_messages:
            raise ValueError("memory_keep_recent must be strictly less than memory_max_messages")
        return value


@lru_cache(maxsize=1)
def get_agent_config() -> AgentConfig:
    """Return a cached AgentConfig instance loaded from environment."""
    return AgentConfig()


class APIConfig(BaseSettings):
    """Configuration for the FastAPI backend, CORS, security seam, and rate limiting."""

    model_config = SettingsConfigDict(
        env_prefix="DOCHAT_API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    title: str = Field(default="DocChat Knowledge Intelligence API")
    version: str = Field(default="0.8.0")
    environment: Literal["development", "staging", "production"] = Field(default="development")
    debug: bool = Field(default=False)

    # CORS configured strictly via environment (comma-separated or JSON list)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8501"])
    cors_allow_credentials: bool = Field(default=True)
    cors_allow_methods: list[str] = Field(default_factory=lambda: ["GET", "POST", "DELETE", "OPTIONS"])
    cors_allow_headers: list[str] = Field(
        default_factory=lambda: ["Authorization", "Content-Type", "X-Request-ID"]
    )

    # Request limits & rate limiting
    max_request_body_bytes: int = Field(default=30 * 1024 * 1024, gt=0)
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_requests: int = Field(default=60, ge=1, le=10_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Development-only auth defaults (replaced by JWT auth provider in Stage 6).
    # Production fails closed (401) unless a real AuthProvider is wired.
    dev_default_user_id: str = Field(default="dev_user")
    dev_default_workspace_id: str = Field(default="dev_workspace")
    allow_dev_workspace_header: bool = Field(default=False)

    # SSE stream settings
    sse_heartbeat_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    # When True in production, reject missing/placeholder JWT secrets at startup (instead of 401 fail-closed).
    strict_production_validation: bool = Field(default=False)


def validate_production_settings(
    api_cfg: APIConfig,
    auth_cfg: AuthConfig,
    db_cfg: DatabaseConfig,
) -> None:
    """Fail fast on clearly unsafe production settings (never allows weak secrets or wildcard CORS)."""
    if api_cfg.environment != "production":
        return

    from backend.app.core.exceptions import ConfigurationError

    if api_cfg.allow_dev_workspace_header:
        raise ConfigurationError(
            "DOCHAT_API_ALLOW_DEV_WORKSPACE_HEADER cannot be enabled in production.",
            public_message="Unsafe production configuration detected.",
        )

    if api_cfg.cors_allow_credentials and "*" in api_cfg.cors_origins:
        raise ConfigurationError(
            "Wildcard CORS origin '*' is forbidden with credentials enabled in production.",
            public_message="Unsafe production CORS configuration detected.",
        )

    secret = (auth_cfg.jwt_secret_key or "").strip()
    is_placeholder = "replace_with" in secret.lower() or "changeme" in secret.lower()
    if (auth_cfg.enabled or api_cfg.strict_production_validation) and (len(secret) < 32 or is_placeholder):
        raise ConfigurationError(
            "DOCHAT_AUTH_JWT_SECRET_KEY must be a non-placeholder secret >= 32 characters in production.",
            public_message="Production JWT signing secret is missing or weak.",
        )

    if api_cfg.strict_production_validation and not db_cfg.enabled:
        raise ConfigurationError(
            "DOCHAT_DB_ENABLED must be true when strict_production_validation is active.",
            public_message="Production database backend must be enabled.",
        )


@lru_cache(maxsize=1)
def get_api_config() -> APIConfig:
    """Return a cached APIConfig instance loaded from environment."""
    return APIConfig()


class DatabaseConfig(BaseSettings):
    """Configuration for PostgreSQL, pgvector, connection pooling, and object storage."""

    model_config = SettingsConfigDict(
        env_prefix="DOCHAT_DB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = Field(default=False)
    url: str = Field(
        default="postgresql+psycopg://dochat:dochat_dev_password@127.0.0.1:5432/dochat",
        repr=False,
    )
    pool_size: int = Field(default=5, ge=1, le=100)
    max_overflow: int = Field(default=10, ge=0, le=200)
    pool_timeout_seconds: int = Field(default=30, ge=1, le=120)
    pool_recycle_seconds: int = Field(default=1800, ge=60, le=86400)
    embedding_dimension: int = Field(default=384, ge=8, le=4096)
    enable_rls_context: bool = Field(default=True)
    echo_sql: bool = Field(default=False)
    fts_language: str = Field(default="english")
    object_storage_dir: Path = Field(default=Path("data/uploads"))


@lru_cache(maxsize=1)
def get_database_config() -> DatabaseConfig:
    """Return a cached DatabaseConfig instance loaded from environment."""
    return DatabaseConfig()


class AuthConfig(BaseSettings):
    """JWT, Argon2id, refresh-token, and brute-force protection settings."""

    model_config = SettingsConfigDict(
        env_prefix="DOCHAT_AUTH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    enabled: bool = Field(default=False)
    jwt_secret_key: str | None = Field(default=None, repr=False)
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = Field(default="HS256")
    jwt_issuer: str = Field(default="dochat-api")
    jwt_audience: str = Field(default="dochat-client")
    access_token_ttl_minutes: int = Field(default=15, ge=1, le=1440)
    refresh_token_ttl_days: int = Field(default=7, ge=1, le=90)
    password_min_length: int = Field(default=12, ge=8, le=128)
    password_max_length: int = Field(default=128, ge=32, le=512)

    # Dedicated auth rate-limit & brute-force lockout controls
    auth_rate_limit_requests: int = Field(default=10, ge=1, le=1000)
    auth_rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    login_max_failed_attempts: int = Field(default=5, ge=1, le=50)
    login_lockout_seconds: int = Field(default=300, ge=10, le=86400)


@lru_cache(maxsize=1)
def get_auth_config() -> AuthConfig:
    """Return a cached AuthConfig instance loaded from environment."""
    return AuthConfig()
