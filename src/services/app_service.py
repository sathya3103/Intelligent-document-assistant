"""Centralized backend dependency initialization and runtime settings management."""

from __future__ import annotations

from dataclasses import dataclass

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_engine import OllamaLLMEngine
from src.ingestion.pipeline import IngestionPipeline
from src.reliability.grounding_checker import GroundingChecker
from src.reliability.relevance_checker import RelevanceChecker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.services.chat_service import ChatHistoryStore
from src.utils.logging_config import get_logger, setup_logging
from src.vectorstore.chroma_manager import ChromaManager
from src.vectorstore.document_registry import DocumentRegistry

logger = get_logger("services.app")


@dataclass
class BackendServices:
    """Container holding singletons wired across Phases 1-4."""

    config: AppConfig
    embedding_engine: EmbeddingEngine
    chroma_manager: ChromaManager
    registry: DocumentRegistry
    ingestion_pipeline: IngestionPipeline
    hybrid_retriever: HybridRetriever
    llm_engine: OllamaLLMEngine
    relevance_checker: RelevanceChecker
    grounding_checker: GroundingChecker
    answer_generator: AnswerGenerator
    chat_store: ChatHistoryStore


def build_backend_services(config: AppConfig | None = None) -> BackendServices:
    """Initialize all backend components cleanly with lazy model loading."""
    cfg = config or AppConfig.load_with_overrides()
    cfg.ensure_directories()
    setup_logging(cfg.logs_dir, cfg.log_level)

    embedding_engine = EmbeddingEngine(
        model_name=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
        device=cfg.embedding_device,
    )
    chroma_manager = ChromaManager(
        persist_dir=cfg.vectordb_dir,
        collection_name=cfg.chroma_collection_name,
    )
    assert cfg.registry_db_path is not None
    registry = DocumentRegistry(db_path=cfg.registry_db_path)

    ingestion_pipeline = IngestionPipeline(
        config=cfg,
        embedding_engine=embedding_engine,
        chroma_manager=chroma_manager,
        registry=registry,
    )
    hybrid_retriever = HybridRetriever(
        chroma_manager=chroma_manager,
        embedding_engine=embedding_engine,
        config=cfg,
    )
    if chroma_manager.count_chunks() > 0:
        hybrid_retriever.refresh_lexical_index()

    llm_engine = OllamaLLMEngine(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        temperature=cfg.llm_temperature,
        top_p=cfg.llm_top_p,
        num_predict=cfg.llm_max_tokens,
        num_ctx=cfg.llm_num_ctx,
        timeout_seconds=cfg.llm_timeout_seconds,
    )
    relevance_checker = RelevanceChecker(
        similarity_threshold=cfg.similarity_threshold,
        min_term_coverage=cfg.min_term_coverage,
    )
    grounding_checker = GroundingChecker(
        embedding_engine=embedding_engine,
        llm_engine=llm_engine if cfg.use_llm_verifier else None,
        use_semantic_similarity=cfg.use_semantic_grounding,
        use_llm_verifier=cfg.use_llm_verifier,
    )
    answer_generator = AnswerGenerator(
        config=cfg,
        retriever=hybrid_retriever,
        llm_engine=llm_engine,
        relevance_checker=relevance_checker,
        registry=registry,
        grounding_checker=grounding_checker,
    )
    chat_store = ChatHistoryStore(processed_dir=cfg.processed_dir)

    logger.info("Initialized BackendServices (collection='%s').", cfg.chroma_collection_name)
    return BackendServices(
        config=cfg,
        embedding_engine=embedding_engine,
        chroma_manager=chroma_manager,
        registry=registry,
        ingestion_pipeline=ingestion_pipeline,
        hybrid_retriever=hybrid_retriever,
        llm_engine=llm_engine,
        relevance_checker=relevance_checker,
        grounding_checker=grounding_checker,
        answer_generator=answer_generator,
        chat_store=chat_store,
    )


def apply_runtime_settings(
    services: BackendServices,
    new_config: AppConfig,
) -> tuple[bool, str]:
    """Persist validated settings and update active instances without reloading models unnecessarily."""
    old_cfg = services.config
    new_config.save_runtime_settings()

    heavy_changed = (
        old_cfg.embedding_model != new_config.embedding_model
        or old_cfg.chroma_collection_name != new_config.chroma_collection_name
        or old_cfg.reranker_model != new_config.reranker_model
    )

    services.config = new_config
    services.ingestion_pipeline.config = new_config
    services.hybrid_retriever.config = new_config
    services.answer_generator.config = new_config

    services.embedding_engine.batch_size = new_config.embedding_batch_size
    services.hybrid_retriever.reranker.enabled = new_config.reranker_enabled

    services.llm_engine.base_url = new_config.ollama_base_url.rstrip("/")
    services.llm_engine.model = new_config.ollama_model
    services.llm_engine.temperature = new_config.llm_temperature
    services.llm_engine.top_p = new_config.llm_top_p
    services.llm_engine.num_predict = new_config.llm_max_tokens
    services.llm_engine.num_ctx = new_config.llm_num_ctx
    services.llm_engine.timeout_seconds = new_config.llm_timeout_seconds

    services.relevance_checker.similarity_threshold = new_config.similarity_threshold
    services.relevance_checker.min_term_coverage = new_config.min_term_coverage

    services.grounding_checker.use_semantic_similarity = new_config.use_semantic_grounding
    services.grounding_checker.use_llm_verifier = new_config.use_llm_verifier
    services.grounding_checker.llm_engine = (
        services.llm_engine if new_config.use_llm_verifier else None
    )

    if heavy_changed:
        return (
            True,
            "Settings saved. Changing the embedding model, collection name, or reranker model "
            "requires reinitializing cached backend resources (and re-indexing if embedding model changed).",
        )
    return False, "Settings validated, applied live, and saved to disk."
