"""Dense semantic vector retriever backed by ChromaDB and SentenceTransformers."""

from __future__ import annotations

from src.embeddings.embedding_engine import EmbeddingEngine
from src.retrieval.mmr import maximal_marginal_relevance
from src.retrieval.models import RetrievedChunk
from src.vectorstore.chroma_manager import ChromaManager


class VectorRetriever:
    """Retrieves semantically similar chunks from ChromaDB with optional MMR."""

    def __init__(
        self,
        chroma_manager: ChromaManager,
        embedding_engine: EmbeddingEngine,
    ) -> None:
        self.chroma_manager = chroma_manager
        self.embedding_engine = embedding_engine

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        use_mmr: bool = False,
        mmr_lambda: float = 0.65,
        fetch_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Search ChromaDB for dense semantic matches, optionally applying MMR."""
        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0:
            return []
        if self.chroma_manager.count_chunks() == 0:
            return []

        query_embedding = self.embedding_engine.embed_query(cleaned_query)
        candidate_k = max(top_k, fetch_k or (top_k * 3 if use_mmr else top_k))

        raw_hits = self.chroma_manager.query_similar(
            query_embedding=query_embedding,
            top_k=candidate_k,
            doc_ids=doc_ids,
            include_embeddings=use_mmr,
        )
        if not raw_hits:
            return []

        candidates: list[RetrievedChunk] = []
        embedding_map: dict[str, list[float]] = {}
        for rank, hit in enumerate(raw_hits, start=1):
            meta = hit.get("metadata") or {}
            cid = str(hit["chunk_id"])
            if use_mmr and "embedding" in hit:
                embedding_map[cid] = hit["embedding"]

            cos_sim = float(hit.get("cosine_similarity", hit.get("similarity", 0.0)))
            cos_dist = float(hit.get("cosine_distance", hit.get("distance", 1.0 - cos_sim)))

            candidates.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "")),
                    doc_name=str(meta.get("doc_name", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    section_heading=str(meta.get("section_heading") or "") or None,
                    source_location=str(meta.get("source_location", "")),
                    text=str(hit.get("text", "")),
                    retrieval_method="vector",
                    score=cos_sim,
                    cosine_distance=cos_dist,
                    cosine_similarity=cos_sim,
                    vector_rank=rank,
                    metadata=dict(meta),
                )
            )

        if use_mmr:
            return maximal_marginal_relevance(
                query_embedding=query_embedding,
                candidates=candidates,
                candidate_embeddings=embedding_map,
                top_k=top_k,
                lambda_mult=mmr_lambda,
                use_candidate_scores=False,
            )

        return candidates[:top_k]
