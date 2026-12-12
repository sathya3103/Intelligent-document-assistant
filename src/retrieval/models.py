"""Structured data models for retrieval results and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RetrievedChunk:
    """Single retrieved chunk with full score provenance across retrieval stages."""

    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    section_heading: str | None
    source_location: str
    text: str
    retrieval_method: str
    score: float
    cosine_distance: float | None = None
    cosine_similarity: float | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    mmr_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResponse:
    """Complete retrieval output including ranked chunks, latency, and diagnostics."""

    query: str
    method: str
    results: list[RetrievedChunk]
    latency_ms: float
    reranker_used: bool = False
    reranker_fallback_reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
