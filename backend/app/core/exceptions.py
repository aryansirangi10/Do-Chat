"""Structured domain exceptions separating internal details from safe user messages."""

from __future__ import annotations

from typing import Any


class DoChatError(Exception):
    """Base exception carrying a machine-readable error code and safe public message."""

    default_code: str = "DOCHAT_ERROR"
    default_public_message: str = "An unexpected processing error occurred."

    def __init__(
        self,
        internal_message: str | None = None,
        *,
        public_message: str | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code or self.default_code
        self.public_message = public_message or self.default_public_message
        self.internal_message = internal_message or self.public_message
        self.details = details or {}
        super().__init__(self.internal_message)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize only safe fields suitable for API or UI responses."""
        return {"error_code": self.code, "message": self.public_message}


class ConfigurationError(DoChatError):
    default_code = "CONFIGURATION_ERROR"
    default_public_message = "System configuration is invalid."


class PDFValidationError(DoChatError):
    default_code = "PDF_VALIDATION_ERROR"
    default_public_message = "The uploaded file is not a valid supported PDF."


class PDFExtractionError(DoChatError):
    default_code = "PDF_EXTRACTION_ERROR"
    default_public_message = "Unable to extract text from the uploaded PDF."


class OCRError(DoChatError):
    default_code = "OCR_ERROR"
    default_public_message = "OCR processing failed for the scanned PDF."


class ChunkingError(DoChatError):
    default_code = "CHUNKING_ERROR"
    default_public_message = "Unable to split document content into chunks."


class EmbeddingError(DoChatError):
    default_code = "EMBEDDING_ERROR"
    default_public_message = "Unable to generate text embeddings."


class VectorStoreError(DoChatError):
    default_code = "VECTOR_STORE_ERROR"
    default_public_message = "Vector index operation failed."


class RetrievalError(DoChatError):
    default_code = "RETRIEVAL_ERROR"
    default_public_message = "Document retrieval failed."


class RerankingError(DoChatError):
    default_code = "RERANKING_ERROR"
    default_public_message = "Result reranking failed."


class ContextBuildError(DoChatError):
    default_code = "CONTEXT_BUILD_ERROR"
    default_public_message = "Unable to construct retrieval context."


class LLMProviderError(DoChatError):
    default_code = "LLM_PROVIDER_ERROR"
    default_public_message = "The language model service is temporarily unavailable."


class AgentError(DoChatError):
    default_code = "AGENT_ERROR"
    default_public_message = "Unable to process your question right now."


class NotFoundError(DoChatError):
    default_code = "NOT_FOUND"
    default_public_message = "The requested resource was not found."


class AuthorizationError(DoChatError):
    default_code = "UNAUTHORIZED"
    default_public_message = "Authentication is required to access this resource."


class ForbiddenError(DoChatError):
    default_code = "FORBIDDEN"
    default_public_message = "You do not have permission to perform this action."


class ConflictError(DoChatError):
    default_code = "CONFLICT"
    default_public_message = "The request conflicts with an existing resource."


class PayloadTooLargeError(DoChatError):
    default_code = "PAYLOAD_TOO_LARGE"
    default_public_message = "The request payload exceeds the maximum allowed size."


class RateLimitExceededError(DoChatError):
    default_code = "RATE_LIMIT_EXCEEDED"
    default_public_message = "Too many requests. Please slow down and try again."


class DatabaseError(DoChatError):
    default_code = "DATABASE_ERROR"
    default_public_message = "A database operation failed."


class StorageError(DoChatError):
    default_code = "STORAGE_ERROR"
    default_public_message = "Document storage operation failed."
