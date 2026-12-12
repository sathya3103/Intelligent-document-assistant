"""Centralized configuration for the Intelligent Document Assistant."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class AppConfig(BaseModel):
    """Validated application configuration optimized for 8 GB RAM CPU-only Windows."""

    app_name: str = Field(default="Intelligent Document Assistant")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    # Directory paths
    data_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("DATA_DIR", "data")))
    upload_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR", "data/uploads")))
    processed_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("PROCESSED_DIR", "data/processed")))
    evaluation_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("EVALUATION_DIR", "data/evaluation")))
    vectordb_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("VECTORDB_DIR", "vectordb")))
    logs_dir: Path = Field(default_factory=lambda: _resolve_path(os.getenv("LOGS_DIR", "logs")))

    # Ingestion & validation
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt")
    max_file_size_mb: int = Field(default=50, ge=1, le=200)

    # Chunking
    chunking_strategy: Literal["fixed", "recursive", "structure_aware"] = Field(
        default=os.getenv("CHUNKING_STRATEGY", "recursive")  # type: ignore[arg-type]
    )
    chunk_size: int = Field(default=int(os.getenv("CHUNK_SIZE", "600")), ge=100, le=4000)
    chunk_overlap: int = Field(default=int(os.getenv("CHUNK_OVERLAP", "100")), ge=0, le=1000)
    chunk_separators: list[str] = Field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])

    # Embeddings (lazy-loaded, small batch for 8 GB RAM)
    embedding_model: str = Field(
        default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_batch_size: int = Field(default=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")), ge=1, le=128)
    embedding_device: Literal["cpu", "cuda"] = Field(default="cpu")

    # Vector DB & Registry
    chroma_collection_name: str = Field(default=os.getenv("CHROMA_COLLECTION_NAME", "documents"))
    registry_db_path: Path | None = None

    # Retrieval defaults (Phase 2+)
    retrieval_strategy: Literal["vector", "bm25", "hybrid", "hybrid_rerank"] = Field(
        default=os.getenv("RETRIEVAL_STRATEGY", "hybrid")  # type: ignore[arg-type]
    )
    top_k: int = Field(default=int(os.getenv("TOP_K", "5")), ge=1, le=30)
    similarity_threshold: float = Field(default=float(os.getenv("SIMILARITY_THRESHOLD", "0.25")), ge=0.0, le=1.0)
    rrf_k: int = Field(default=int(os.getenv("RRF_K", "60")), ge=1, le=200)
    mmr_enabled: bool = Field(default=os.getenv("MMR_ENABLED", "false").lower() == "true")
    mmr_lambda: float = Field(default=float(os.getenv("MMR_LAMBDA", "0.65")), ge=0.0, le=1.0)
    reranker_enabled: bool = Field(default=os.getenv("RERANKER_ENABLED", "false").lower() == "true")
    reranker_model: str = Field(
        default=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )

    # Ollama defaults (Phase 3+)
    ollama_base_url: str = Field(default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ollama_model: str = Field(default=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
    llm_temperature: float = Field(default=float(os.getenv("LLM_TEMPERATURE", "0.1")), ge=0.0, le=2.0)
    llm_top_p: float = Field(default=float(os.getenv("LLM_TOP_P", "0.9")), ge=0.0, le=1.0)
    llm_num_ctx: int = Field(default=int(os.getenv("LLM_NUM_CTX", "2048")), ge=512, le=8192)
    llm_max_tokens: int = Field(default=int(os.getenv("LLM_MAX_TOKENS", "512")), ge=64, le=4096)
    llm_timeout_seconds: int = Field(default=int(os.getenv("LLM_TIMEOUT_SECONDS", "120")), ge=10, le=600)
    max_history_turns: int = Field(default=int(os.getenv("MAX_HISTORY_TURNS", "4")), ge=0, le=20)
    min_term_coverage: float = Field(default=float(os.getenv("MIN_TERM_COVERAGE", "0.2")), ge=0.0, le=1.0)

    # Reliability defaults (Phase 4)
    enable_reliability_checks: bool = Field(default=os.getenv("ENABLE_RELIABILITY_CHECKS", "true").lower() == "true")
    enable_self_correction: bool = Field(default=os.getenv("ENABLE_SELF_CORRECTION", "true").lower() == "true")
    use_semantic_grounding: bool = Field(default=os.getenv("USE_SEMANTIC_GROUNDING", "false").lower() == "true")
    use_llm_verifier: bool = Field(default=os.getenv("USE_LLM_VERIFIER", "false").lower() == "true")

    @field_validator("chroma_collection_name")
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or len(cleaned) < 3:
            raise ValueError("Chroma collection name must be at least 3 characters.")
        return cleaned

    @model_validator(mode="after")
    def _validate_relationships(self) -> "AppConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than chunk_size ({self.chunk_size})."
            )
        if self.registry_db_path is None:
            self.registry_db_path = self.processed_dir / "document_registry.db"
        return self

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.upload_dir,
            self.processed_dir,
            self.evaluation_dir,
            self.vectordb_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def settings_file_path(self) -> Path:
        return self.processed_dir / "settings.json"

    def save_runtime_settings(self) -> Path:
        """Persist mutable configuration values to disk."""
        self.ensure_directories()
        serializable = self.model_dump(mode="json")
        self.settings_file_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        return self.settings_file_path

    @classmethod
    def load_with_overrides(cls, settings_path: Path | None = None) -> "AppConfig":
        """Load base config and overlay persisted runtime settings if present."""
        base = cls()
        target = settings_path or base.settings_file_path
        if target.exists():
            try:
                raw = json.loads(target.read_text(encoding="utf-8"))
                merged = {**base.model_dump(mode="python"), **raw}
                return cls.model_validate(merged)
            except Exception:
                return base
        return base
