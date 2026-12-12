"""Unified hybrid retrieval orchestrator combining dense, BM25, RRF, MMR, and optional reranking."""

from __future__ import annotations

import time
from typing import Literal

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.mmr import maximal_marginal_relevance
from src.retrieval.models import RetrievalResponse, RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_retriever import VectorRetriever
from src.utils.logging_config import get_logger
from src.vectorstore.chroma_manager import ChromaManager

logger = get_logger("retrieval.hybrid")

RetrievalStrategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]


class HybridRetriever:
    """Orchestrates dense, sparse BM25, RRF fusion, MMR, and optional reranking."""

    def __init__(
        self,
        chroma_manager: ChromaManager,
        embedding_engine: EmbeddingEngine,
        config: AppConfig | None = None,
        vector_retriever: VectorRetriever | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.chroma_manager = chroma_manager
        self.embedding_engine = embedding_engine
        self.vector_retriever = vector_retriever or VectorRetriever(chroma_manager, embedding_engine)
        self.bm25_retriever = bm25_retriever or BM25Retriever(chroma_manager)
        self.reranker = reranker or CrossEncoderReranker(
            model_name=self.config.reranker_model,
            enabled=self.config.reranker_enabled,
            device=self.config.embedding_device,
        )

    def refresh_lexical_index(self) -> int:
        """Rebuild the in-memory BM25 index after document ingestion or deletion."""
        return self.bm25_retriever.refresh()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        strategy: RetrievalStrategy | None = None,
        doc_ids: list[str] | None = None,
        use_mmr: bool | None = None,
        mmr_lambda: float | None = None,
        rrf_k: int | None = None,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> RetrievalResponse:
        """Execute configured retrieval pipeline and return results with full provenance and latency."""
        start = time.perf_counter()
        active_strategy: RetrievalStrategy = strategy or self.config.retrieval_strategy
        k = top_k if top_k is not None else self.config.top_k
        apply_mmr = use_mmr if use_mmr is not None else self.config.mmr_enabled
        active_lambda = mmr_lambda if mmr_lambda is not None else self.config.mmr_lambda
        active_rrf_k = rrf_k if rrf_k is not None else self.config.rrf_k

        cleaned_query = query.strip()
        if not cleaned_query or k <= 0 or self.chroma_manager.count_chunks() == 0:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return RetrievalResponse(
                query=query,
                method=active_strategy,
                results=[],
                latency_ms=elapsed,
                diagnostics={"reason": "Empty query, non-positive top_k, or empty corpus."},
            )

        reranker_used = False
        fallback_reason: str | None = None
        diagnostics: dict[str, object] = {
            "strategy": active_strategy,
            "top_k": k,
            "mmr_enabled": apply_mmr,
            "mmr_lambda": active_lambda,
            "rrf_k": active_rrf_k,
        }

        results: list[RetrievedChunk]
        if active_strategy == "vector":
            results = self.vector_retriever.retrieve(
                query=cleaned_query,
                top_k=k,
                doc_ids=doc_ids,
                use_mmr=apply_mmr,
                mmr_lambda=active_lambda,
            )
            diagnostics["vector_candidates"] = len(results)

        elif active_strategy == "bm25":
            results = self.bm25_retriever.retrieve(
                query=cleaned_query,
                top_k=k,
                doc_ids=doc_ids,
            )
            diagnostics["bm25_candidates"] = len(results)

        elif active_strategy in ("hybrid", "hybrid_rerank"):
            pool_k = max(k * 3, 15)
            vec_hits = self.vector_retriever.retrieve(
                query=cleaned_query,
                top_k=pool_k,
                doc_ids=doc_ids,
                use_mmr=False,
            )
            bm25_hits = self.bm25_retriever.retrieve(
                query=cleaned_query,
                top_k=pool_k,
                doc_ids=doc_ids,
            )

            fused_pool = reciprocal_rank_fusion(
                vector_results=vec_hits,
                bm25_results=bm25_hits,
                rrf_k=active_rrf_k,
                vector_weight=vector_weight,
                bm25_weight=bm25_weight,
                top_k=pool_k,
            )
            diagnostics["vector_candidates"] = len(vec_hits)
            diagnostics["bm25_candidates"] = len(bm25_hits)
            diagnostics["fused_candidates"] = len(fused_pool)

            if apply_mmr and fused_pool:
                emb_map = self.chroma_manager.get_embeddings_by_ids(
                    [c.chunk_id for c in fused_pool]
                )
                query_emb = self.embedding_engine.embed_query(cleaned_query)
                mmr_limit = pool_k if active_strategy == "hybrid_rerank" else k
                fused_pool = maximal_marginal_relevance(
                    query_embedding=query_emb,
                    candidates=fused_pool,
                    candidate_embeddings=emb_map,
                    top_k=mmr_limit,
                    lambda_mult=active_lambda,
                    use_candidate_scores=True,
                )

            if active_strategy == "hybrid_rerank":
                rerank_out = self.reranker.rerank(
                    query=cleaned_query,
                    candidates=fused_pool,
                    top_k=k,
                )
                results = rerank_out.chunks
                reranker_used = rerank_out.used
                fallback_reason = rerank_out.fallback_reason
            else:
                results = fused_pool[:k]
        else:
            raise ValueError(f"Unsupported retrieval strategy: {active_strategy}")

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return RetrievalResponse(
            query=query,
            method=active_strategy,
            results=results,
            latency_ms=elapsed,
            reranker_used=reranker_used,
            reranker_fallback_reason=fallback_reason,
            diagnostics=diagnostics,
        )
