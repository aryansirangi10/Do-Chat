"""Application dependency container supporting PostgreSQL+pgvector, JWT/RBAC, and local dev mode."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from backend.app.agent.graph import AgentWorkflow, create_default_workflow
from backend.app.agent.llm import GeminiLLMProvider
from backend.app.core.auth_security import Argon2PasswordHasher, JWTService
from backend.app.core.config import (
    AgentConfig,
    APIConfig,
    AuthConfig,
    DatabaseConfig,
    RAGConfig,
    get_agent_config,
    get_api_config,
    get_auth_config,
    get_database_config,
    get_rag_config,
)
from backend.app.core.exceptions import AuthorizationError
from backend.app.core.jwt_auth import JWTAuthProvider
from backend.app.core.rate_limit import InMemoryRateLimiter, RateLimiterProtocol
from backend.app.core.security import AuthContext, AuthProviderProtocol, DevelopmentAuthProvider
from backend.app.db.session import DatabaseManager
from backend.app.rag.chunker import DocumentChunker
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.embeddings import HuggingFaceEmbeddingsProvider
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.pdf_loader import PDFLoader
from backend.app.rag.pgvector_store import PgVectorStore
from backend.app.rag.postgres_fts import PostgresFullTextRetriever
from backend.app.rag.reranker import CrossEncoderReranker
from backend.app.repositories.auth_memory import InMemoryAuthRepository
from backend.app.repositories.auth_postgres import PostgresAuthRepository
from backend.app.repositories.auth_protocols import AuthRepositoryProtocol
from backend.app.repositories.memory import (
    InMemoryConversationRepository,
    InMemoryDocumentRepository,
)
from backend.app.repositories.postgres import (
    PostgresConversationRepository,
    PostgresDocumentRepository,
)
from backend.app.repositories.protocols import (
    ConversationRepositoryProtocol,
    DocumentRepositoryProtocol,
)
from backend.app.services.auth_service import AuthService, WorkspaceService
from backend.app.services.chat_service import ChatService
from backend.app.services.document_service import DocumentService
from backend.app.storage.local import LocalFileObjectStorage
from backend.app.storage.protocols import ObjectStorageProtocol


class _FailClosedAuthProvider:
    """Rejects all requests with 401 when non-dev environments lack JWT configuration."""

    def resolve(self, request: Request) -> AuthContext:
        raise AuthorizationError(
            "Production JWT authentication is not configured.",
            public_message="Authentication is required to access this resource.",
            code="AUTH_REQUIRED",
        )


@dataclass(slots=True)
class AppContainer:
    """Holds all wired services, repositories, auth, DB manager, and config for one app instance."""

    api_config: APIConfig
    rag_config: RAGConfig
    agent_config: AgentConfig
    db_config: DatabaseConfig
    auth_config: AuthConfig
    auth_provider: AuthProviderProtocol
    rate_limiter: RateLimiterProtocol
    auth_rate_limiter: RateLimiterProtocol
    auth_repository: AuthRepositoryProtocol
    document_repository: DocumentRepositoryProtocol
    conversation_repository: ConversationRepositoryProtocol
    retriever: HybridRetriever
    workflow: AgentWorkflow
    document_service: DocumentService
    chat_service: ChatService
    workspace_service: WorkspaceService
    auth_service: AuthService | None = None
    database_manager: DatabaseManager | None = None
    object_storage: ObjectStorageProtocol | None = None

    @property
    def persistence_mode(self) -> str:
        return "postgresql_pgvector" if self.database_manager is not None else "in_memory_dev"

    @property
    def auth_mode(self) -> str:
        if isinstance(self.auth_provider, JWTAuthProvider):
            return "jwt_rbac"
        if isinstance(self.auth_provider, DevelopmentAuthProvider):
            return "dev_stub"
        if isinstance(self.auth_provider, _FailClosedAuthProvider):
            return "fail_closed_unconfigured"
        return "custom"


def build_default_container(
    *,
    api_config: APIConfig | None = None,
    rag_config: RAGConfig | None = None,
    agent_config: AgentConfig | None = None,
    db_config: DatabaseConfig | None = None,
    auth_config: AuthConfig | None = None,
    auth_provider: AuthProviderProtocol | None = None,
    rate_limiter: RateLimiterProtocol | None = None,
    auth_rate_limiter: RateLimiterProtocol | None = None,
    auth_repository: AuthRepositoryProtocol | None = None,
    document_repository: DocumentRepositoryProtocol | None = None,
    conversation_repository: ConversationRepositoryProtocol | None = None,
    workflow_and_retriever: tuple[AgentWorkflow, HybridRetriever] | None = None,
    database_manager: DatabaseManager | None = None,
    object_storage: ObjectStorageProtocol | None = None,
) -> AppContainer:
    """Assemble an AppContainer with strict production auth fail-closed guarantees."""
    a_cfg = api_config or get_api_config()
    r_cfg = rag_config or get_rag_config()
    ag_cfg = agent_config or get_agent_config()
    d_cfg = db_config or get_database_config()
    au_cfg = auth_config or get_auth_config()

    db_mgr = database_manager
    use_postgres = db_mgr is not None or d_cfg.enabled

    if use_postgres and db_mgr is None:
        db_mgr = DatabaseManager(d_cfg)

    if use_postgres and db_mgr is not None:
        auth_repo: AuthRepositoryProtocol = auth_repository or PostgresAuthRepository(db_mgr)
        doc_repo: DocumentRepositoryProtocol = document_repository or PostgresDocumentRepository(db_mgr)
        conv_repo: ConversationRepositoryProtocol = conversation_repository or PostgresConversationRepository(db_mgr)
        storage: ObjectStorageProtocol | None = object_storage or LocalFileObjectStorage(d_cfg.object_storage_dir)

        if workflow_and_retriever is not None:
            wf, ret = workflow_and_retriever
        else:
            embedder = HuggingFaceEmbeddingsProvider(
                model_name=r_cfg.embedding_model_name,
                device=r_cfg.embedding_device,
                batch_size=r_cfg.embedding_batch_size,
                normalize_embeddings=r_cfg.normalize_embeddings,
            )
            pg_store = PgVectorStore(
                db_manager=db_mgr,
                embedding_provider=embedder,
                embedding_dimension=d_cfg.embedding_dimension,
            )
            fts = PostgresFullTextRetriever(db_manager=db_mgr, language=d_cfg.fts_language)
            reranker = (
                CrossEncoderReranker(
                    model_name=r_cfg.reranker_model_name,
                    device=r_cfg.reranker_device,
                    batch_size=r_cfg.reranker_batch_size,
                )
                if r_cfg.enable_reranking
                else None
            )
            ret = HybridRetriever(pg_store, fts, reranker=reranker, config=r_cfg)
            wf = AgentWorkflow(
                retriever=ret,
                context_builder=ContextBuilder(r_cfg),
                llm=GeminiLLMProvider(ag_cfg),
                config=ag_cfg,
            )
    else:
        auth_repo = auth_repository or InMemoryAuthRepository()
        doc_repo = document_repository or InMemoryDocumentRepository()
        conv_repo = conversation_repository or InMemoryConversationRepository()
        storage = object_storage
        wf, ret = workflow_and_retriever or create_default_workflow(
            rag_config=r_cfg,
            agent_config=ag_cfg,
        )

    # Wire JWT auth when enabled or secret is provided; NEVER allow dev auth outside development.
    jwt_service: JWTService | None = None
    auth_service: AuthService | None = None
    should_use_jwt = au_cfg.enabled or bool(au_cfg.jwt_secret_key and len(au_cfg.jwt_secret_key.strip()) >= 32)
    if should_use_jwt:
        jwt_service = JWTService(au_cfg)
        hasher = Argon2PasswordHasher()
        auth_service = AuthService(
            config=au_cfg,
            repository=auth_repo,
            password_hasher=hasher,
            jwt_service=jwt_service,
        )

    if auth_provider is not None:
        resolved_auth: AuthProviderProtocol = auth_provider
    elif jwt_service is not None:
        resolved_auth = JWTAuthProvider(jwt_service=jwt_service, auth_repository=auth_repo)
    elif a_cfg.environment == "development":
        resolved_auth = DevelopmentAuthProvider(a_cfg)
    else:
        resolved_auth = _FailClosedAuthProvider()

    limiter = rate_limiter or InMemoryRateLimiter(
        max_requests=a_cfg.rate_limit_requests,
        window_seconds=a_cfg.rate_limit_window_seconds,
    )
    auth_limiter = auth_rate_limiter or InMemoryRateLimiter(
        max_requests=au_cfg.auth_rate_limit_requests,
        window_seconds=au_cfg.auth_rate_limit_window_seconds,
    )

    doc_service = DocumentService(
        loader=PDFLoader(r_cfg),
        chunker=DocumentChunker(r_cfg),
        retriever=ret,
        repository=doc_repo,
        rag_config=r_cfg,
        object_storage=storage,
    )
    chat_service = ChatService(
        workflow=wf,
        conversation_repository=conv_repo,
        document_repository=doc_repo,
    )
    workspace_service = WorkspaceService(repository=auth_repo)
    return AppContainer(
        api_config=a_cfg,
        rag_config=r_cfg,
        agent_config=ag_cfg,
        db_config=d_cfg,
        auth_config=au_cfg,
        auth_provider=resolved_auth,
        rate_limiter=limiter,
        auth_rate_limiter=auth_limiter,
        auth_repository=auth_repo,
        document_repository=doc_repo,
        conversation_repository=conv_repo,
        retriever=ret,
        workflow=wf,
        document_service=doc_service,
        chat_service=chat_service,
        workspace_service=workspace_service,
        auth_service=auth_service,
        database_manager=db_mgr,
        object_storage=storage,
    )
