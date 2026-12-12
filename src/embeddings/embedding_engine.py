"""Lazy-loaded, CPU-optimized sentence embedding engine."""

from __future__ import annotations

import gc
from typing import Callable, Sequence

from src.utils.logging_config import get_logger

logger = get_logger("embeddings.engine")


class EmbeddingEngine:
    """Wrapper around SentenceTransformer with lazy loading and small-batch encoding."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 16,
        device: str = "cpu",
        model_loader: Callable[[str, str], object] | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, batch_size)
        self.device = device
        self._model_loader = model_loader
        self._model: object | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying embedding model has been loaded into RAM."""
        return self._model is not None

    def _ensure_loaded(self) -> object:
        if self._model is None:
            logger.info(
                "Lazy-loading embedding model '%s' on device='%s'",
                self.model_name,
                self.device,
            )
            if self._model_loader is not None:
                self._model = self._model_loader(self.model_name, self.device)
            else:
                from sentence_transformers import SentenceTransformer

                try:
                    self._model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                        local_files_only=True,
                    )
                except Exception:
                    self._model = SentenceTransformer(
                        self.model_name,
                        device=self.device,
                    )
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized dense vectors in small batches to protect 8 GB RAM."""
        if not texts:
            return []

        model = self._ensure_loaded()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            encoded = model.encode(  # type: ignore[attr-defined]
                batch,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            for row in encoded:
                vectors.append([float(val) for val in row.tolist()])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a single query string."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([cleaned])[0]

    @property
    def embedding_dimension(self) -> int:
        """Return vector dimensionality (loads model if not yet loaded)."""
        model = self._ensure_loaded()
        dim = model.get_sentence_embedding_dimension()  # type: ignore[attr-defined]
        return int(dim)

    def unload(self) -> None:
        """Release model references and trigger garbage collection to free RAM."""
        if self._model is not None:
            self._model = None
            gc.collect()
            logger.info("Unloaded embedding model '%s' from memory.", self.model_name)
