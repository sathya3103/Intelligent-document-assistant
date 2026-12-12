"""Optional lightweight cross-encoder reranker with strict lazy loading and fallback."""

from __future__ import annotations

import gc
from dataclasses import dataclass, replace
from typing import Callable

from src.retrieval.models import RetrievedChunk
from src.utils.logging_config import get_logger

logger = get_logger("retrieval.reranker")


@dataclass(slots=True)
class RerankOutput:
    """Outcome of an optional reranking step."""

    chunks: list[RetrievedChunk]
    used: bool
    fallback_reason: str | None = None


class CrossEncoderReranker:
    """Optional CPU cross-encoder reranker; disabled by default for 8 GB RAM safety."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        enabled: bool = False,
        device: str = "cpu",
        allow_download: bool = True,
        model_loader: Callable[[str, str], object] | None = None,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self.device = device
        self.allow_download = allow_download
        self._model_loader = model_loader
        self._model: object | None = None
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True only if the cross-encoder weights have been loaded into RAM."""
        return self._model is not None

    def _ensure_loaded(self) -> object | None:
        if not self.enabled:
            return None
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            return None

        try:
            logger.info("Lazy-loading optional reranker '%s' on '%s'.", self.model_name, self.device)
            if self._model_loader is not None:
                self._model = self._model_loader(self.model_name, self.device)
            else:
                from sentence_transformers import CrossEncoder

                try:
                    self._model = CrossEncoder(
                        self.model_name,
                        device=self.device,
                        local_files_only=True,
                    )
                except Exception as local_err:
                    if not self.allow_download:
                        raise RuntimeError(
                            f"Reranker model '{self.model_name}' not found in local cache."
                        ) from local_err
                    self._model = CrossEncoder(self.model_name, device=self.device)
            return self._model
        except Exception as err:
            self._load_error = f"Reranker unavailable ({type(err).__name__}: {err})"
            logger.warning("%s; falling back to base retrieval order.", self._load_error)
            return None

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> RerankOutput:
        """Rerank candidates if enabled and available; otherwise return candidates unchanged."""
        if not candidates:
            return RerankOutput(chunks=[], used=False, fallback_reason=None)

        limit = top_k if top_k is not None else len(candidates)
        if not self.enabled:
            return RerankOutput(
                chunks=candidates[:limit],
                used=False,
                fallback_reason="Reranker is disabled by configuration.",
            )

        model = self._ensure_loaded()
        if model is None:
            return RerankOutput(
                chunks=candidates[:limit],
                used=False,
                fallback_reason=self._load_error or "Reranker model failed to load.",
            )

        try:
            pairs = [(query, chunk.text) for chunk in candidates]
            scores = model.predict(pairs, show_progress_bar=False)  # type: ignore[attr-defined]
            scored_pairs = sorted(
                zip(candidates, [float(s) for s in scores]),
                key=lambda item: item[1],
                reverse=True,
            )

            reranked: list[RetrievedChunk] = []
            for rank, (chunk, score) in enumerate(scored_pairs[:limit], start=1):
                reranked.append(
                    replace(
                        chunk,
                        score=score,
                        rerank_score=score,
                        rerank_rank=rank,
                        retrieval_method=f"{chunk.retrieval_method}+rerank",
                    )
                )
            return RerankOutput(chunks=reranked, used=True, fallback_reason=None)
        except Exception as err:
            reason = f"Reranking failed at inference ({type(err).__name__}: {err})"
            logger.warning("%s; falling back to base retrieval order.", reason)
            return RerankOutput(
                chunks=candidates[:limit],
                used=False,
                fallback_reason=reason,
            )

    def unload(self) -> None:
        """Unload cross-encoder from memory if loaded."""
        if self._model is not None:
            self._model = None
            gc.collect()
            logger.info("Unloaded reranker model '%s'.", self.model_name)
