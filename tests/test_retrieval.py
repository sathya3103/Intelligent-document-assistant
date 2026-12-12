"""Comprehensive tests for Phase 2 dense, BM25, RRF hybrid, MMR, reranker, and benchmark."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.evaluation.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.evaluation.retrieval_benchmark import run_retrieval_comparison
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.bm25_retriever import BM25Retriever, tokenize_text
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.mmr import maximal_marginal_relevance
from src.retrieval.models import RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever


class _TopicAwareFakeEmbedder:
    """Deterministic unit-norm embedder encoding topic clusters for retrieval/MMR testing."""

    TOPICS = {
        "vector": 0,
        "chroma": 0,
        "semantic": 0,
        "embedding": 0,
        "bm25": 1,
        "lexical": 1,
        "keyword": 1,
        "token": 1,
        "jwt": 2,
        "authentication": 2,
        "security": 2,
        "err-4092": 3,
        "deletion": 3,
        "mmr": 4,
        "diversity": 4,
        "redundancy": 4,
        "logs": 5,
        "retention": 5,
        "rrf": 6,
        "fusion": 6,
    }

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(
        self,
        sentences: list[str],
        batch_size: int = 16,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        rows = []
        for text in sentences:
            vec = np.zeros(self.dim, dtype=np.float32)
            lowered = text.lower()
            for word, axis in self.TOPICS.items():
                if word in lowered:
                    vec[axis] += 2.0
            digest = hashlib.sha256(lowered.encode("utf-8")).digest()
            for idx in range(7, self.dim):
                vec[idx] += digest[idx] / 1000.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


class _FakeCrossEncoder:
    """Deterministic mock CrossEncoder scoring query-term overlap."""

    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False) -> list[float]:
        scores: list[float] = []
        for query, text in pairs:
            q_tokens = set(tokenize_text(query))
            t_tokens = set(tokenize_text(text))
            overlap = len(q_tokens & t_tokens)
            scores.append(float(overlap) / max(1, len(q_tokens)))
        return scores


def _build_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        vectordb_dir=tmp_path / "vectordb",
        logs_dir=tmp_path / "logs",
        registry_db_path=tmp_path / "data" / "processed" / "registry.db",
        chunk_size=220,
        chunk_overlap=30,
        embedding_batch_size=16,
    )


def _seed_corpus(tmp_path: Path, engine: EmbeddingEngine) -> tuple[IngestionPipeline, dict[str, str]]:
    cfg = _build_config(tmp_path)
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)
    docs = {
        "doc_vec.txt": (
            "# Semantic Embeddings\n\n"
            "Chroma vector embeddings enable semantic search across technical manuals.\n\n"
            "Chroma vector embeddings enable semantic search across policy guides."
        ),
        "doc_lex.txt": (
            "# Error Codes\n\n"
            "Error code ERR-4092 happens during concurrent deletion of indexed documents.\n\n"
            "JWT authentication tokens expire after 15 minutes."
        ),
    }
    doc_ids: dict[str, str] = {}
    for name, text in docs.items():
        p = tmp_path / name
        p.write_text(text, encoding="utf-8")
        res = pipeline.ingest_file(p)
        doc_ids[name] = res.doc_id
    return pipeline, doc_ids


def test_vector_bm25_and_metadata_filtering(tmp_path: Path) -> None:
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _TopicAwareFakeEmbedder())
    pipeline, doc_ids = _seed_corpus(tmp_path, engine)

    vec_ret = VectorRetriever(pipeline.chroma_manager, engine)
    bm25_ret = BM25Retriever(pipeline.chroma_manager)

    # Dense retrieval + score interpretation
    dense_hits = vec_ret.retrieve("semantic vector embeddings", top_k=2)
    assert len(dense_hits) == 2
    assert dense_hits[0].doc_name == "doc_vec.txt"
    assert dense_hits[0].cosine_distance is not None
    assert dense_hits[0].cosine_similarity is not None
    assert pytest.approx(1.0 - dense_hits[0].cosine_distance, abs=1e-5) == dense_hits[0].cosine_similarity

    # Metadata filtering to doc_lex only
    filtered_dense = vec_ret.retrieve("semantic", top_k=5, doc_ids=[doc_ids["doc_lex.txt"]])
    assert all(hit.doc_id == doc_ids["doc_lex.txt"] for hit in filtered_dense)

    # BM25 exact acronym/error-code retrieval + doc filtering
    bm25_hits = bm25_ret.retrieve("ERR-4092", top_k=3)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0].doc_name == "doc_lex.txt"
    assert bm25_hits[0].bm25_rank == 1
    assert bm25_hits[0].bm25_score and bm25_hits[0].bm25_score > 0

    filtered_bm25 = bm25_ret.retrieve("ERR-4092", top_k=3, doc_ids=[doc_ids["doc_vec.txt"]])
    assert filtered_bm25 == []


def test_empty_corpus_and_empty_query_handling(tmp_path: Path) -> None:
    cfg = _build_config(tmp_path)
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _TopicAwareFakeEmbedder())
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)
    hybrid = HybridRetriever(pipeline.chroma_manager, engine, config=cfg)

    for strategy in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        res_empty_corpus = hybrid.retrieve("test query", strategy=strategy)  # type: ignore[arg-type]
        assert res_empty_corpus.results == []

        res_empty_query = hybrid.retrieve("   ", strategy=strategy)  # type: ignore[arg-type]
        assert res_empty_query.results == []


def test_rrf_fusion_deduplicates_and_preserves_provenance() -> None:
    c1 = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_name="a.txt",
        page_number=1,
        chunk_index=0,
        section_heading=None,
        source_location="a.txt#page=1",
        text="shared top chunk",
        retrieval_method="vector",
        score=0.9,
        cosine_similarity=0.9,
        cosine_distance=0.1,
        vector_rank=1,
    )
    c2 = RetrievedChunk(
        chunk_id="c2",
        doc_id="d1",
        doc_name="a.txt",
        page_number=2,
        chunk_index=1,
        section_heading=None,
        source_location="a.txt#page=2",
        text="vector only chunk",
        retrieval_method="vector",
        score=0.7,
        cosine_similarity=0.7,
        cosine_distance=0.3,
        vector_rank=2,
    )
    c1_bm25 = RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        doc_name="a.txt",
        page_number=1,
        chunk_index=0,
        section_heading=None,
        source_location="a.txt#page=1",
        text="shared top chunk",
        retrieval_method="bm25",
        score=5.5,
        bm25_score=5.5,
        bm25_rank=2,
    )
    c3 = RetrievedChunk(
        chunk_id="c3",
        doc_id="d2",
        doc_name="b.txt",
        page_number=1,
        chunk_index=0,
        section_heading=None,
        source_location="b.txt#page=1",
        text="bm25 top chunk",
        retrieval_method="bm25",
        score=8.1,
        bm25_score=8.1,
        bm25_rank=1,
    )

    fused = reciprocal_rank_fusion([c1, c2], [c3, c1_bm25], rrf_k=60)
    ids = [item.chunk_id for item in fused]
    assert len(ids) == len(set(ids)) == 3
    # c1 appears in both lists -> highest combined RRF score
    assert fused[0].chunk_id == "c1"
    assert fused[0].vector_rank == 1
    assert fused[0].bm25_rank == 2
    assert fused[0].bm25_score == 5.5
    assert fused[0].cosine_similarity == 0.9
    expected_rrf = round((1.0 / 61.0) + (1.0 / 62.0), 8)
    assert fused[0].rrf_score == expected_rrf


def test_mmr_reduces_redundancy_when_lambda_is_low() -> None:
    q_emb = [1.0, 0.0, 0.0]
    cands = [
        RetrievedChunk("dup1", "d1", "a.txt", 1, 0, None, "", "dup one", "vector", 0.99, cosine_similarity=0.99),
        RetrievedChunk("dup2", "d1", "a.txt", 1, 1, None, "", "dup two", "vector", 0.98, cosine_similarity=0.98),
        RetrievedChunk("div1", "d2", "b.txt", 1, 0, None, "", "diverse topic", "vector", 0.85, cosine_similarity=0.85),
    ]
    embs = {
        "dup1": [0.99, 0.14, 0.0],
        "dup2": [0.985, 0.17, 0.0],  # Almost identical to dup1
        "div1": [0.70, 0.0, 0.71],   # Orthogonal diversity component
    }

    pure_rel = maximal_marginal_relevance(q_emb, cands, embs, top_k=2, lambda_mult=1.0)
    assert [c.chunk_id for c in pure_rel] == ["dup1", "dup2"]

    diverse = maximal_marginal_relevance(q_emb, cands, embs, top_k=2, lambda_mult=0.3)
    assert [c.chunk_id for c in diverse] == ["dup1", "div1"]
    assert diverse[1].mmr_score is not None


def test_reranker_disabled_default_fallback_and_enabled_behavior(tmp_path: Path) -> None:
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _TopicAwareFakeEmbedder())
    pipeline, _ = _seed_corpus(tmp_path, engine)
    cfg = _build_config(tmp_path)

    # 1. Disabled by default -> never loads model
    default_reranker = CrossEncoderReranker()
    assert default_reranker.enabled is False
    assert default_reranker.is_loaded is False

    hybrid_default = HybridRetriever(pipeline.chroma_manager, engine, config=cfg, reranker=default_reranker)
    res_disabled = hybrid_default.retrieve("ERR-4092", top_k=2, strategy="hybrid_rerank")
    assert len(res_disabled.results) == 2
    assert res_disabled.reranker_used is False
    assert "disabled" in (res_disabled.reranker_fallback_reason or "").lower()
    assert default_reranker.is_loaded is False

    # 2. Enabled but loader fails -> graceful fallback to RRF results
    def broken_loader(name: str, device: str) -> object:
        raise RuntimeError("Missing model weights")

    broken_reranker = CrossEncoderReranker(enabled=True, model_loader=broken_loader)
    hybrid_broken = HybridRetriever(pipeline.chroma_manager, engine, config=cfg, reranker=broken_reranker)
    res_fallback = hybrid_broken.retrieve("ERR-4092", top_k=2, strategy="hybrid_rerank")
    assert len(res_fallback.results) == 2
    assert res_fallback.reranker_used is False
    assert "Missing model weights" in (res_fallback.reranker_fallback_reason or "")

    # 3. Enabled with working cross-encoder -> reranks and sets rerank_score/rank
    working_reranker = CrossEncoderReranker(enabled=True, model_loader=lambda *_: _FakeCrossEncoder())
    hybrid_working = HybridRetriever(pipeline.chroma_manager, engine, config=cfg, reranker=working_reranker)
    res_reranked = hybrid_working.retrieve("ERR-4092 concurrent deletion", top_k=2, strategy="hybrid_rerank")
    assert res_reranked.reranker_used is True
    assert working_reranker.is_loaded is True
    assert res_reranked.results[0].doc_name == "doc_lex.txt"
    assert res_reranked.results[0].rerank_rank == 1
    assert res_reranked.results[0].rerank_score is not None


def test_retrieval_metrics_and_comparative_benchmark(tmp_path: Path) -> None:
    assert precision_at_k(["a", "b", "c"], {"a", "c"}, k=3) == pytest.approx(2 / 3)
    assert recall_at_k(["a", "b", "c"], {"a", "c", "d"}, k=3) == pytest.approx(2 / 3)
    assert reciprocal_rank_at_k(["x", "a", "c"], {"a", "c"}, k=3) == pytest.approx(0.5)
    assert hit_rate_at_k(["x", "y"], {"a"}, k=2) == 0.0

    fake_engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _TopicAwareFakeEmbedder())
    working_reranker = CrossEncoderReranker(enabled=True, model_loader=lambda *_: _FakeCrossEncoder())
    summaries, ground_truth = run_retrieval_comparison(
        workspace_dir=tmp_path / "bench",
        embedding_engine=fake_engine,
        reranker=working_reranker,
        top_k=3,
    )

    assert len(ground_truth) == 8
    assert len(summaries) == 5
    labels = [s.label for s in summaries]
    assert labels == ["Vector-only", "BM25-only", "Hybrid (RRF)", "Hybrid + MMR", "Hybrid + Reranking"]
    for summary in summaries:
        assert 0.0 <= summary.precision_at_k <= 1.0
        assert 0.0 <= summary.recall_at_k <= 1.0
        assert 0.0 <= summary.mrr <= 1.0
        assert 0.0 <= summary.hit_rate_at_k <= 1.0
        assert summary.avg_latency_ms >= 0.0
