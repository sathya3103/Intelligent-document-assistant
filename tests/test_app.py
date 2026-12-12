"""Tests for Phase 5 Streamlit pages, backend services, persistence, and error handling."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from streamlit.testing.v1 import AppTest

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_engine import OllamaLLMEngine
from src.ingestion.pipeline import IngestionPipeline
from src.reliability.grounding_checker import GroundingChecker
from src.reliability.relevance_checker import RelevanceChecker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.services.app_service import (
    BackendServices,
    apply_runtime_settings,
    build_backend_services,
)
from src.services.chat_service import ChatHistoryStore
from src.services.dashboard_service import get_dashboard_snapshot
from src.services.ui_state import set_services_override
from src.vectorstore.chroma_manager import ChromaManager
from src.vectorstore.document_registry import DocumentRegistry


class _UIFakeEmbedder:
    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        rows = []
        for s in sentences:
            digest = hashlib.sha256(s.lower().encode("utf-8")).digest()
            vec = np.array([digest[i % len(digest)] / 255.0 for i in range(16)], dtype=np.float32)
            if any(k in s.lower() for k in ("leave", "policy", "days", "rag")):
                vec[0] += 3.0
            vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return 16


def _build_isolated_services(
    tmp_path: Path,
    ollama_online: bool = True,
    answer_text: str = "Employees receive 20 paid annual leave days [Policy.txt, p. 1].",
) -> BackendServices:
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        vectordb_dir=tmp_path / "vectordb",
        logs_dir=tmp_path / "logs",
        registry_db_path=tmp_path / "data" / "processed" / "registry.db",
        chunk_size=240,
        chunk_overlap=30,
        similarity_threshold=0.25,
    )
    cfg.ensure_directories()

    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _UIFakeEmbedder())
    chroma = ChromaManager(cfg.vectordb_dir, cfg.chroma_collection_name)
    assert cfg.registry_db_path is not None
    registry = DocumentRegistry(cfg.registry_db_path)
    pipeline = IngestionPipeline(
        config=cfg,
        embedding_engine=engine,
        chroma_manager=chroma,
        registry=registry,
    )
    retriever = HybridRetriever(chroma, engine, config=cfg)

    session = MagicMock(spec=requests.Session)
    if ollama_online:
        get_resp = MagicMock(spec=requests.Response)
        get_resp.status_code = 200
        get_resp.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}
        post_resp = MagicMock(spec=requests.Response)
        post_resp.status_code = 200
        post_resp.json.return_value = {
            "model": "qwen2.5:3b",
            "message": {"role": "assistant", "content": answer_text},
            "prompt_eval_count": 60,
            "eval_count": 15,
        }
        session.get.return_value = get_resp
        session.post.return_value = post_resp
    else:
        session.get.side_effect = requests.ConnectionError("Offline")
        session.post.side_effect = requests.ConnectionError("Offline")

    llm = OllamaLLMEngine(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        session=session,
    )
    rel_checker = RelevanceChecker(
        similarity_threshold=cfg.similarity_threshold,
        min_term_coverage=cfg.min_term_coverage,
    )
    grounding_checker = GroundingChecker(embedding_engine=engine)
    answer_gen = AnswerGenerator(
        config=cfg,
        retriever=retriever,
        llm_engine=llm,
        relevance_checker=rel_checker,
        registry=registry,
        grounding_checker=grounding_checker,
    )
    chat_store = ChatHistoryStore(processed_dir=cfg.processed_dir)
    return BackendServices(
        config=cfg,
        embedding_engine=engine,
        chroma_manager=chroma,
        registry=registry,
        ingestion_pipeline=pipeline,
        hybrid_retriever=retriever,
        llm_engine=llm,
        relevance_checker=rel_checker,
        grounding_checker=grounding_checker,
        answer_generator=answer_gen,
        chat_store=chat_store,
    )


def test_backend_initialization_is_lazy_and_empty_dashboard_snapshot(tmp_path: Path) -> None:
    cfg = AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        vectordb_dir=tmp_path / "vectordb",
        logs_dir=tmp_path / "logs",
        registry_db_path=tmp_path / "data" / "processed" / "registry.db",
    )
    services = build_backend_services(cfg)
    assert services.embedding_engine.is_loaded is False
    assert services.hybrid_retriever.reranker.is_loaded is False

    snap = get_dashboard_snapshot(services, check_ollama=False)
    assert snap["total_documents"] == 0
    assert snap["total_chunks"] == 0
    assert snap["total_questions"] == 0
    assert snap["avg_retrieval_latency_ms"] is None
    assert snap["avg_generation_latency_ms"] is None


def test_document_upload_deduplication_and_deletion_via_services(tmp_path: Path) -> None:
    services = _build_isolated_services(tmp_path)

    saved1 = services.ingestion_pipeline.save_uploaded_bytes(
        "Policy.txt",
        b"Employees receive 20 paid annual leave days per year.",
    )
    res1 = services.ingestion_pipeline.ingest_file(saved1, doc_name="Policy.txt")
    assert res1.status == "indexed"

    # Duplicate content rejected cleanly
    saved2 = services.ingestion_pipeline.save_uploaded_bytes(
        "Policy_Copy.txt",
        b"Employees receive 20 paid annual leave days per year.",
    )
    res2 = services.ingestion_pipeline.ingest_file(saved2, doc_name="Policy_Copy.txt")
    assert res2.status == "duplicate"
    assert services.chroma_manager.count_chunks() == res1.chunk_count

    # Deletion cleans ChromaDB and Registry
    assert services.ingestion_pipeline.delete_document(res1.doc_id, delete_source_file=True) is True
    assert services.chroma_manager.count_chunks() == 0
    assert services.registry.get_stats()["indexed_docs"] == 0


def test_chat_history_persistence_and_missing_ollama_handling(tmp_path: Path) -> None:
    services = _build_isolated_services(tmp_path, ollama_online=False)
    doc_path = services.ingestion_pipeline.save_uploaded_bytes(
        "Policy.txt",
        b"Employees receive 20 paid annual leave days per year.",
    )
    services.ingestion_pipeline.ingest_file(doc_path, doc_name="Policy.txt")
    services.hybrid_retriever.refresh_lexical_index()

    res = services.answer_generator.generate_answer(
        "How many paid annual leave days do employees receive?"
    )
    assert res.ollama_available is False
    assert res.error_message is not None

    serialized = services.chat_store.serialize_generated_answer(res)
    services.chat_store.record_query_result(res)
    services.chat_store.save_messages("conv1", [{"role": "user", "content": res.question}, serialized])

    reloaded = services.chat_store.load_state()
    assert reloaded["conversation_id"] == "conv1"
    assert len(reloaded["messages"]) == 2
    assert reloaded["messages"][1]["ollama_available"] is False
    assert len(services.chat_store.get_query_metrics()) == 1


def test_settings_persistence_and_heavy_reinit_detection(tmp_path: Path) -> None:
    services = _build_isolated_services(tmp_path)

    updated = services.config.model_copy(
        update={"top_k": 8, "llm_temperature": 0.3, "chunk_size": 500, "chunk_overlap": 80}
    )
    needs_reinit, _ = apply_runtime_settings(services, updated)
    assert needs_reinit is False
    assert services.answer_generator.config.top_k == 8
    assert services.llm_engine.temperature == 0.3

    reloaded = AppConfig.load_with_overrides(services.config.settings_file_path)
    assert reloaded.top_k == 8
    assert reloaded.chunk_size == 500

    heavy_updated = services.config.model_copy(update={"embedding_model": "BAAI/bge-small-en-v1.5"})
    needs_reinit_heavy, msg = apply_runtime_settings(services, heavy_updated)
    assert needs_reinit_heavy is True
    assert "reinitializing" in msg.lower()


def test_streamlit_pages_render_cleanly_with_apptest(tmp_path: Path) -> None:
    services = _build_isolated_services(tmp_path)
    doc_path = services.ingestion_pipeline.save_uploaded_bytes(
        "Policy.txt",
        b"Employees receive 20 paid annual leave days per calendar year.",
    )
    services.ingestion_pipeline.ingest_file(doc_path, doc_name="Policy.txt")
    services.hybrid_retriever.refresh_lexical_index()

    ROOT = Path(__file__).resolve().parent.parent
    set_services_override(services)
    try:
        # 0. Entry point app.py navigation & sidebar
        at_app = AppTest.from_file(str(ROOT / "app.py"))
        at_app.run(timeout=20)
        assert not at_app.exception

        # 1. Dashboard page
        at_dash = AppTest.from_file(str(ROOT / "pages/dashboard.py"))
        at_dash.run(timeout=20)
        assert not at_dash.exception
        assert at_dash.metric[0].value == "1"  # Total Documents

        # 2. Documents page
        at_docs = AppTest.from_file(str(ROOT / "pages/documents.py"))
        at_docs.run(timeout=20)
        assert not at_docs.exception
        assert at_docs.metric[0].value == "1"

        # 3. Chat page -> submit question & verify reliability + citation rendering
        at_chat = AppTest.from_file(str(ROOT / "pages/chat.py"))
        at_chat.run(timeout=20)
        assert not at_chat.exception
        at_chat.chat_input[0].set_value("How many paid annual leave days do employees receive?").run(timeout=20)
        assert not at_chat.exception
        assert len(at_chat.session_state["chat_messages"]) == 2
        assistant_msg = at_chat.session_state["chat_messages"][1]
        assert assistant_msg["reliability"]["answer_faithfulness"] == "Supported"
        assert len(assistant_msg["citations"]) == 1

        # 4. Retrieval Explorer page -> submit query & compare strategies
        at_ret = AppTest.from_file(str(ROOT / "pages/retrieval_explorer.py"))
        at_ret.run(timeout=20)
        assert not at_ret.exception
        at_ret.text_input[0].set_value("annual leave days")
        at_ret.button[0].click().run(timeout=20)
        assert not at_ret.exception
        assert any("Primary Results" in sh.value for sh in at_ret.subheader)

        # 5. Evaluation page -> clean pending state without fabricated scores
        at_eval = AppTest.from_file(str(ROOT / "pages/evaluation.py"))
        at_eval.run(timeout=20)
        assert not at_eval.exception
        assert any("No evaluation reports saved yet" in info.value for info in at_eval.info)

        # 6. Settings page -> submit form & verify persistence
        at_set = AppTest.from_file(str(ROOT / "pages/settings.py"))
        at_set.run(timeout=20)
        assert not at_set.exception
        at_set.button[0].click().run(timeout=20)
        assert not at_set.exception
        assert services.config.settings_file_path.exists()
    finally:
        set_services_override(None)
