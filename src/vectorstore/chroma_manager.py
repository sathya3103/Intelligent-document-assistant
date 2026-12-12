"""Persistent ChromaDB vector store manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from src.ingestion.models import TextChunk
from src.utils.logging_config import get_logger

logger = get_logger("vectorstore.chroma")


class ChromaManager:
    """Manages persistent ChromaDB storage, batch upserts, queries, and deletions."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "documents",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        batch_size: int = 16,
    ) -> int:
        """Upsert chunk texts, embeddings, and metadata in small batches."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        step = max(1, batch_size)
        for start in range(0, len(chunks), step):
            batch_chunks = chunks[start : start + step]
            batch_embeddings = embeddings[start : start + step]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                embeddings=batch_embeddings,
                metadatas=[c.to_chroma_metadata() for c in batch_chunks],
            )
        logger.info("Upserted %d chunks into Chroma collection '%s'.", len(chunks), self.collection_name)
        return len(chunks)

    def delete_document_chunks(self, doc_id: str) -> int:
        """Delete all chunks belonging to doc_id and return the count deleted."""
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self._collection.delete(ids=ids)
        logger.info("Deleted %d chunks for doc_id='%s' from ChromaDB.", len(ids), doc_id)
        return len(ids)

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """Retrieve all stored chunks and metadata for a specific document."""
        result = self._collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas"],
        )
        return self._unpack_get_result(result)

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Return all stored chunks and metadata (used for BM25 indexing and inspection)."""
        result = self._collection.get(include=["documents", "metadatas"])
        return self._unpack_get_result(result)

    def get_embeddings_by_ids(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        """Fetch stored embedding vectors from ChromaDB by chunk ID."""
        if not chunk_ids:
            return {}
        result = self._collection.get(ids=chunk_ids, include=["embeddings"])
        ids = result.get("ids") or []
        embeddings = result.get("embeddings")
        if embeddings is None:
            return {}
        mapping: dict[str, list[float]] = {}
        for idx, cid in enumerate(ids):
            if idx < len(embeddings) and embeddings[idx] is not None:
                emb = embeddings[idx]
                mapping[cid] = emb.tolist() if hasattr(emb, "tolist") else list(emb)
        return mapping

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        include_embeddings: bool = False,
    ) -> list[dict[str, Any]]:
        """Query top-K chunks by Chroma cosine distance and convert to cosine similarity.

        ChromaDB configured with ``hnsw:space = cosine`` returns cosine distance
        ``d = 1.0 - cos_sim`` in ``[0.0, 2.0]``. We expose both ``cosine_distance``
        and clamped ``cosine_similarity = max(0.0, min(1.0, 1.0 - d))``.
        """
        total = self.count_chunks()
        if total == 0:
            return []

        n_results = min(max(1, top_k), total)
        where_filter = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        includes = ["documents", "metadatas", "distances"]
        if include_embeddings:
            includes.append("embeddings")

        raw = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=includes,
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]
        embeddings = (raw.get("embeddings") or [[]])[0] if include_embeddings else [None] * len(ids)

        matches: list[dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            cosine_distance = float(distances[idx]) if idx < len(distances) else 1.0
            raw_cosine_similarity = 1.0 - cosine_distance
            cosine_similarity = max(0.0, min(1.0, raw_cosine_similarity))
            item: dict[str, Any] = {
                "chunk_id": chunk_id,
                "text": docs[idx] if idx < len(docs) else "",
                "metadata": metas[idx] if idx < len(metas) else {},
                "cosine_distance": cosine_distance,
                "cosine_similarity": cosine_similarity,
                "raw_cosine_similarity": raw_cosine_similarity,
                "distance": cosine_distance,
                "similarity": cosine_similarity,
            }
            if include_embeddings and idx < len(embeddings) and embeddings[idx] is not None:
                emb = embeddings[idx]
                item["embedding"] = emb.tolist() if hasattr(emb, "tolist") else list(emb)
            matches.append(item)
        return matches

    def count_chunks(self) -> int:
        """Return total number of chunks in the active collection."""
        return int(self._collection.count())

    def reset_collection(self) -> None:
        """Drop and recreate the collection cleanly."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._get_or_create_collection()

    @staticmethod
    def _unpack_get_result(result: dict[str, Any]) -> list[dict[str, Any]]:
        ids = result.get("ids") or []
        docs = result.get("documents") or []
        metas = result.get("metadatas") or []
        items: list[dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            items.append(
                {
                    "chunk_id": chunk_id,
                    "text": docs[idx] if idx < len(docs) else "",
                    "metadata": metas[idx] if idx < len(metas) else {},
                }
            )
        items.sort(key=lambda item: int(item.get("metadata", {}).get("chunk_index", 0)))
        return items
