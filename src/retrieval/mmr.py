"""Maximal Marginal Relevance (MMR) selection for relevance-diversity trade-off."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.retrieval.models import RetrievedChunk


def _normalize_vector(vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def maximal_marginal_relevance(
    query_embedding: list[float] | np.ndarray,
    candidates: list[RetrievedChunk],
    candidate_embeddings: dict[str, list[float]],
    top_k: int,
    lambda_mult: float = 0.65,
    use_candidate_scores: bool = False,
) -> list[RetrievedChunk]:
    """Select up to top_k diverse yet relevant chunks using Maximal Marginal Relevance.

    ``lambda_mult`` in ``[0.0, 1.0]`` controls the trade-off:
    - ``1.0`` maximizes pure relevance (no redundancy penalty).
    - ``0.0`` maximizes diversity relative to already selected chunks.
    """
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError(f"mmr_lambda must be between 0.0 and 1.0, got {lambda_mult}.")
    if not candidates or top_k <= 0:
        return []

    target_k = min(top_k, len(candidates))
    q_vec = _normalize_vector(query_embedding)

    emb_map: dict[str, np.ndarray] = {
        cid: _normalize_vector(vec) for cid, vec in candidate_embeddings.items() if vec
    }

    # Compute base relevance per candidate in [0, 1]
    raw_scores = [c.score for c in candidates]
    max_raw = max(raw_scores) if raw_scores else 1.0
    min_raw = min(raw_scores) if raw_scores else 0.0

    rel_scores: list[float] = []
    for cand in candidates:
        if use_candidate_scores:
            if max_raw > min_raw:
                rel = (cand.score - min_raw) / (max_raw - min_raw)
            else:
                rel = 1.0 if cand.score > 0 else 0.0
        elif cand.chunk_id in emb_map:
            rel = max(0.0, float(np.dot(q_vec, emb_map[cand.chunk_id])))
        elif cand.cosine_similarity is not None:
            rel = cand.cosine_similarity
        else:
            rel = cand.score
        rel_scores.append(rel)

    selected_indices: list[int] = []
    remaining_indices = list(range(len(candidates)))
    mmr_scores_by_idx: dict[int, float] = {}

    # Pick first item strictly by highest relevance
    best_first = max(remaining_indices, key=lambda idx: rel_scores[idx])
    selected_indices.append(best_first)
    remaining_indices.remove(best_first)
    mmr_scores_by_idx[best_first] = rel_scores[best_first]

    while remaining_indices and len(selected_indices) < target_k:
        best_idx = remaining_indices[0]
        best_mmr = float("-inf")

        for idx in remaining_indices:
            cid = candidates[idx].chunk_id
            if cid in emb_map:
                cand_vec = emb_map[cid]
                max_sim_to_selected = max(
                    (
                        float(np.dot(cand_vec, emb_map[candidates[sel].chunk_id]))
                        for sel in selected_indices
                        if candidates[sel].chunk_id in emb_map
                    ),
                    default=0.0,
                )
            else:
                max_sim_to_selected = 0.0

            mmr_val = lambda_mult * rel_scores[idx] - (1.0 - lambda_mult) * max_sim_to_selected
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_idx = idx

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)
        mmr_scores_by_idx[best_idx] = best_mmr

    reranked: list[RetrievedChunk] = []
    for idx in selected_indices:
        orig = candidates[idx]
        reranked.append(
            replace(
                orig,
                mmr_score=round(float(mmr_scores_by_idx[idx]), 6),
                retrieval_method=f"{orig.retrieval_method}+mmr"
                if "mmr" not in orig.retrieval_method
                else orig.retrieval_method,
            )
        )
    return reranked
