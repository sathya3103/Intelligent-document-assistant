"""Hybrid score fusion algorithms (Reciprocal Rank Fusion)."""

from __future__ import annotations

from dataclasses import replace

from src.retrieval.models import RetrievedChunk


def reciprocal_rank_fusion(
    vector_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse dense vector and BM25 ranked lists via weighted Reciprocal Rank Fusion.

    Formula:
        ``rrf_score(c) = vector_weight / (rrf_k + vector_rank) + bm25_weight / (rrf_k + bm25_rank)``

    Deduplicates chunks by ``chunk_id`` and preserves per-retriever ranks and scores.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")
    if vector_weight < 0.0 or bm25_weight < 0.0:
        raise ValueError("Fusion weights must be non-negative.")

    merged: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for default_rank, chunk in enumerate(vector_results, start=1):
        rank = chunk.vector_rank or default_rank
        contribution = vector_weight / (rrf_k + rank)
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + contribution
        merged[chunk.chunk_id] = replace(
            chunk,
            vector_rank=rank,
            retrieval_method="hybrid",
        )

    for default_rank, chunk in enumerate(bm25_results, start=1):
        rank = chunk.bm25_rank or default_rank
        contribution = bm25_weight / (rrf_k + rank)
        rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + contribution
        if chunk.chunk_id in merged:
            existing = merged[chunk.chunk_id]
            merged[chunk.chunk_id] = replace(
                existing,
                bm25_score=chunk.bm25_score,
                bm25_rank=rank,
            )
        else:
            merged[chunk.chunk_id] = replace(
                chunk,
                bm25_rank=rank,
                retrieval_method="hybrid",
            )

    fused: list[RetrievedChunk] = []
    for cid, chunk in merged.items():
        score = round(rrf_scores[cid], 8)
        fused.append(replace(chunk, score=score, rrf_score=score))

    fused.sort(
        key=lambda item: (
            item.score,
            item.cosine_similarity if item.cosine_similarity is not None else -1.0,
            item.bm25_score if item.bm25_score is not None else -1.0,
        ),
        reverse=True,
    )

    return fused[:top_k] if top_k is not None else fused
