"""Tests for lazy embeddings, persistent ChromaDB, registry, deduplication, and deletion."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path

import numpy as np
import pytest

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.ingestion.models import DuplicateDocumentError
from src.ingestion.pipeline import IngestionPipeline
from src.vectorstore.chroma_manager import ChromaManager
from src.vectorstore.document_registry import DocumentRegistry


class _FakeSentenceModel:
    """Deterministic lightweight mock matching SentenceTransformer.encode API."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.batch_sizes_seen: list[int] = []

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 16,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        self.batch_sizes_seen.append(batch_size)
        rows = []
        for text in sentences:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = np.array([digest[i % len(digest)] / 255.0 for i in range(self.dim)], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


def _build_test_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        vectordb_dir=tmp_path / "vectordb",
        logs_dir=tmp_path / "logs",
        registry_db_path=tmp_path / "data" / "processed" / "registry.db",
        chunk_size=180,
        chunk_overlap=30,
        embedding_batch_size=16,
    )


def test_embedding_engine_lazy_loads_and_batches() -> None:
    fake_model = _FakeSentenceModel(dim=16)
    calls = 0

    def loader(name: str, device: str) -> object:
        nonlocal calls
        calls += 1
        return fake_model

    engine = EmbeddingEngine(batch_size=16, model_loader=loader)
    assert engine.is_loaded is False
    assert calls == 0

    texts = [f"Chunk text number {i}" for i in range(25)]
    vectors = engine.embed_texts(texts)

    assert engine.is_loaded is True
    assert calls == 1
    assert len(vectors) == 25
    assert len(vectors[0]) == 16
    assert fake_model.batch_sizes_seen == [16, 16]


def test_persistence_across_restart_and_deduplication(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    fake_model = _FakeSentenceModel(dim=16)
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: fake_model)
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)

    doc1 = tmp_path / "policy.txt"
    doc1.write_text(
        "# Leave Policy\n\nEmployees receive 20 paid annual leave days.\f"
        "# Remote Work\n\nRemote work requires manager approval.",
        encoding="utf-8",
    )

    res1 = pipeline.ingest_file(doc1)
    assert res1.status == "indexed"
    assert res1.page_count == 2
    assert res1.chunk_count >= 2

    # Duplicate upload with different filename but identical content
    doc1_copy = tmp_path / "policy_copy.txt"
    doc1_copy.write_bytes(doc1.read_bytes())
    dup_res = pipeline.ingest_file(doc1_copy)
    assert dup_res.status == "duplicate"
    assert dup_res.doc_id == res1.doc_id

    with pytest.raises(DuplicateDocumentError):
        pipeline.ingest_file(doc1_copy, raise_on_duplicate=True)

    expected_chunks = res1.chunk_count

    # Simulate application restart by tearing down objects and opening fresh instances
    del pipeline
    gc.collect()

    restarted_chroma = ChromaManager(
        persist_dir=cfg.vectordb_dir,
        collection_name=cfg.chroma_collection_name,
    )
    restarted_registry = DocumentRegistry(db_path=cfg.registry_db_path)  # type: ignore[arg-type]

    assert restarted_chroma.count_chunks() == expected_chunks
    stats = restarted_registry.get_stats()
    assert stats["indexed_docs"] == 1
    assert stats["total_chunks"] == expected_chunks

    query_vec = engine.embed_query("annual leave days")
    hits = restarted_chroma.query_similar(query_vec, top_k=2)
    assert len(hits) == 2
    assert hits[0]["metadata"]["doc_name"] == "policy.txt"


def test_safe_deletion_reindexing_and_failure_recording(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    fake_model = _FakeSentenceModel(dim=16)
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: fake_model)
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)

    doc_a = tmp_path / "alpha.txt"
    doc_a.write_text("Alpha document text repeated. " * 20, encoding="utf-8")
    doc_b = tmp_path / "beta.txt"
    doc_b.write_text("Beta document unique content. " * 10, encoding="utf-8")

    res_a = pipeline.ingest_file(doc_a)
    res_b = pipeline.ingest_file(doc_b)
    assert res_a.status == "indexed"
    assert res_b.status == "indexed"

    # Re-index doc_a with larger chunk size -> fewer chunks, same doc_id
    re_res = pipeline.reindex_document(res_a.doc_id, strategy="fixed", chunk_size=400, chunk_overlap=50)
    assert re_res.doc_id == res_a.doc_id
    assert re_res.chunk_count < res_a.chunk_count
    assert pipeline.chroma_manager.count_chunks() == re_res.chunk_count + res_b.chunk_count

    # Delete doc_a -> doc_b remains untouched
    assert pipeline.delete_document(res_a.doc_id) is True
    assert pipeline.registry.get_document(res_a.doc_id) is None
    assert pipeline.chroma_manager.get_document_chunks(res_a.doc_id) == []
    assert pipeline.chroma_manager.count_chunks() == res_b.chunk_count

    # Failed ingestion is recorded visibly (not silently skipped)
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"corrupt")
    failed = pipeline.ingest_file(corrupt_pdf)
    assert failed.status == "failed"
    assert "corrupt" in failed.message.lower() or "unreadable" in failed.message.lower()
    assert pipeline.registry.get_stats()["failed_docs"] == 1
    consistency = pipeline.verify_store_consistency()
    assert consistency["is_consistent"] is True


def test_cosine_distance_vs_similarity_and_reindex_failure_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_test_config(tmp_path)
    fake_model = _FakeSentenceModel(dim=16)
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: fake_model)
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)

    doc_a = tmp_path / "consistent.txt"
    doc_a.write_text("Consistent indexing text content. " * 12, encoding="utf-8")
    res_a = pipeline.ingest_file(doc_a)
    assert res_a.status == "indexed"
    assert pipeline.verify_store_consistency()["is_consistent"] is True

    # Verify cosine_distance + cosine_similarity conversion
    qvec = engine.embed_query("Consistent indexing text")
    hits = pipeline.chroma_manager.query_similar(qvec, top_k=1, include_embeddings=True)
    assert len(hits) == 1
    hit = hits[0]
    assert pytest.approx(1.0 - hit["cosine_distance"], abs=1e-6) == hit["raw_cosine_similarity"]
    assert 0.0 <= hit["cosine_similarity"] <= 1.0
    assert "embedding" in hit

    # Simulate ChromaDB write failure during reindex -> SQLite must reflect failed status & 0 orphan chunks
    def failing_add_chunks(*args, **kwargs):
        raise RuntimeError("Simulated ChromaDB disk failure")

    monkeypatch.setattr(pipeline.chroma_manager, "add_chunks", failing_add_chunks)
    with pytest.raises(RuntimeError, match="Simulated ChromaDB disk failure"):
        pipeline.reindex_document(res_a.doc_id, strategy="fixed", chunk_size=200, chunk_overlap=20)

    record_after = pipeline.registry.get_document(res_a.doc_id)
    assert record_after is not None
    assert record_after.status == "failed"
    assert record_after.chunk_count == 0
    assert pipeline.chroma_manager.get_document_chunks(res_a.doc_id) == []
    assert pipeline.verify_store_consistency()["is_consistent"] is True

