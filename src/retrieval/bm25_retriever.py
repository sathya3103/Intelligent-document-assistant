"""Sparse keyword retrieval using BM25Okapi over persisted document chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from rank_bm25 import BM25Okapi

from src.retrieval.models import RetrievedChunk
from src.vectorstore.chroma_manager import ChromaManager

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_text(text: str) -> list[str]:
    """Normalize and tokenize text into lowercase alphanumeric/hyphenated terms."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Maintains an in-memory BM25Okapi index synchronized with ChromaDB chunks."""

    def __init__(self, chroma_manager: ChromaManager) -> None:
        self.chroma_manager = chroma_manager
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._indexed_chunk_ids: tuple[str, ...] = ()

    def refresh(self) -> int:
        """Rebuild the BM25 index from all chunks currently stored in ChromaDB."""
        chunks = self.chroma_manager.get_all_chunks()
        self._chunks = chunks
        self._indexed_chunk_ids = tuple(str(c["chunk_id"]) for c in chunks)

        if not chunks:
            self._bm25 = None
            return 0

        tokenized_corpus = [tokenize_text(str(c.get("text", ""))) for c in chunks]
        # Avoid empty-token-only edge case inside rank_bm25
        tokenized_corpus = [tokens if tokens else ["_empty_"] for tokens in tokenized_corpus]
        self._bm25 = self._build_bm25(tokenized_corpus)
        return len(chunks)

    @staticmethod
    def _build_bm25(tokenized_corpus: list[list[str]]) -> BM25Okapi:
        """Build BM25Okapi and guard against zero/negative IDF on tiny corpora (N < 5)."""
        bm25 = BM25Okapi(tokenized_corpus)
        n_docs = len(tokenized_corpus)
        if n_docs < 5 or any(val <= 0.0 for val in bm25.idf.values()):
            doc_freqs: Counter[str] = Counter()
            for tokens in tokenized_corpus:
                doc_freqs.update(set(tokens))
            for term, df in doc_freqs.items():
                if n_docs < 5 or bm25.idf.get(term, 0.0) <= 0.0:
                    bm25.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        return bm25

    def _ensure_synced(self) -> None:
        current_count = self.chroma_manager.count_chunks()
        if current_count == 0:
            self._chunks = []
            self._bm25 = None
            self._indexed_chunk_ids = ()
            return

        if self._bm25 is None or len(self._chunks) != current_count:
            self.refresh()
            return

        # Verify IDs match in case a document was replaced with identical chunk count
        latest_chunks = self.chroma_manager.get_all_chunks()
        latest_ids = tuple(str(c["chunk_id"]) for c in latest_chunks)
        if latest_ids != self._indexed_chunk_ids:
            self._chunks = latest_chunks
            self._indexed_chunk_ids = latest_ids
            tokenized_corpus = [
                tokenize_text(str(c.get("text", ""))) or ["_empty_"] for c in latest_chunks
            ]
            self._bm25 = self._build_bm25(tokenized_corpus)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-K lexical matches ranked by BM25Okapi score."""
        query_tokens = tokenize_text(query)
        if not query_tokens or top_k <= 0:
            return []

        self._ensure_synced()
        if self._bm25 is None or not self._chunks:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed_docs = set(doc_ids) if doc_ids else None

        scored_pairs: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(scores):
            score = float(raw_score)
            if score <= 0.0:
                continue
            meta = self._chunks[idx].get("metadata") or {}
            if allowed_docs is not None and str(meta.get("doc_id", "")) not in allowed_docs:
                continue
            scored_pairs.append((idx, score))

        scored_pairs.sort(key=lambda pair: pair[1], reverse=True)
        top_pairs = scored_pairs[:top_k]

        results: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(top_pairs, start=1):
            chunk = self._chunks[idx]
            meta = chunk.get("metadata") or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk["chunk_id"]),
                    doc_id=str(meta.get("doc_id", "")),
                    doc_name=str(meta.get("doc_name", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    section_heading=str(meta.get("section_heading") or "") or None,
                    source_location=str(meta.get("source_location", "")),
                    text=str(chunk.get("text", "")),
                    retrieval_method="bm25",
                    score=score,
                    bm25_score=score,
                    bm25_rank=rank,
                    metadata=dict(meta),
                )
            )
        return results
