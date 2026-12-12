"""Retrieval, generation, citation, abstention, and contradiction evaluation metrics."""

from __future__ import annotations

import math
from statistics import mean, median
from typing import Any, Sequence

from src.reliability.relevance_checker import extract_meaningful_terms
from src.retrieval.models import RetrievedChunk


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Precision@K over deduplicated top-K retrieved IDs."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids or not retrieved_ids:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    hits = sum(1 for item in top_k if item in relevant_ids)
    return hits / float(k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@K as fraction of relevant IDs retrieved in top-K."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids or not retrieved_ids:
        return 0.0
    top_k = set(list(dict.fromkeys(retrieved_ids))[:k])
    hits = len(top_k & relevant_ids)
    return hits / float(len(relevant_ids))


def reciprocal_rank_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant hit) within top-K."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids or not retrieved_ids:
        return 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    for rank, item in enumerate(top_k, start=1):
        if item in relevant_ids:
            return 1.0 / float(rank)
    return 0.0


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Return 1.0 if at least one relevant ID appears in top-K, else 0.0."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids or not retrieved_ids:
        return 0.0
    top_k = set(list(dict.fromkeys(retrieved_ids))[:k])
    return 1.0 if (top_k & relevant_ids) else 0.0


def compute_latency_stats(latencies_ms: Sequence[float]) -> dict[str, float | int | None]:
    """Compute mean, median (n>=2), and P95 (n>=5) latency statistics."""
    values = sorted(float(v) for v in latencies_ms)
    n = len(values)
    if n == 0:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None}
    mean_val = round(mean(values), 2)
    median_val = round(median(values), 2) if n >= 2 else None
    p95_val = None
    if n >= 5:
        idx = max(0, min(n - 1, math.ceil(0.95 * n) - 1))
        p95_val = round(values[idx], 2)
    return {
        "count": n,
        "mean_ms": mean_val,
        "median_ms": median_val,
        "p95_ms": p95_val,
    }


def context_relevance_score(
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    similarity_threshold: float = 0.25,
) -> float:
    """Estimate fraction of retrieved chunks relevant to the query.

    Documented heuristic (not human judgment): a chunk counts as context-relevant if
    its cosine similarity meets ``similarity_threshold`` (or for BM25-only hits,
    positive BM25 score plus at least one meaningful query-term match).
    """
    if not retrieved_chunks:
        return 0.0

    query_terms = extract_meaningful_terms(query)
    relevant_count = 0
    for chunk in retrieved_chunks:
        if chunk.cosine_similarity is not None:
            if chunk.cosine_similarity >= similarity_threshold:
                relevant_count += 1
        elif chunk.bm25_score is not None and chunk.bm25_score > 0.0:
            chunk_terms = extract_meaningful_terms(chunk.text)
            if not query_terms or (query_terms & chunk_terms):
                relevant_count += 1

    return round(relevant_count / float(len(retrieved_chunks)), 4)


def answer_correctness_score(
    answer: str,
    expected_key_facts: Sequence[str],
    answerable: bool = True,
    abstained: bool = False,
) -> float | None:
    """Compute deterministic key-fact recall against curated expected_key_facts.

    Returns ``None`` for unanswerable cases (evaluated via abstention metrics).
    """
    if not answerable:
        return None
    if abstained or not answer or not answer.strip():
        return 0.0
    if not expected_key_facts:
        return 1.0

    normalized_answer = answer.lower().replace(",", "")
    matched = 0
    for fact in expected_key_facts:
        normalized_fact = fact.lower().replace(",", "").strip()
        if normalized_fact and normalized_fact in normalized_answer:
            matched += 1
    return round(matched / float(len(expected_key_facts)), 4)


def answer_relevance_score(
    question: str,
    answer: str,
    answerable: bool = True,
    abstained: bool = False,
) -> float:
    """Compute deterministic heuristic measuring whether the answer addresses the question.

    Note: Uses meaningful query-term coverage in the generated answer; for unanswerable
    questions, proper abstention receives 1.0 and hallucinated answering receives 0.0.
    """
    if not answer or not answer.strip():
        return 0.0
    if not answerable:
        return 1.0 if abstained else 0.0
    if abstained:
        return 0.0

    q_terms = extract_meaningful_terms(question)
    if not q_terms:
        return 1.0
    a_terms = extract_meaningful_terms(answer)
    return round(len(q_terms & a_terms) / float(len(q_terms)), 4)


def unsupported_claim_rate(total_claims: int, unsupported_claims: int) -> float | None:
    """Return proportion of extracted claims lacking sufficient evidence, or None if 0 claims."""
    if total_claims <= 0:
        return None
    return round(max(0, unsupported_claims) / float(total_claims), 4)


def compute_citation_metrics(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate citation validity, coverage, and precision across evaluated cases."""
    valid_total = sum(int(c.get("valid_citations_count", 0)) for c in case_results)
    invalid_total = sum(int(c.get("invalid_citations_count", 0)) for c in case_results)
    missing_total = sum(int(c.get("missing_citations_count", 0)) for c in case_results)
    coverages = [
        float(c["citation_coverage"])
        for c in case_results
        if c.get("citation_coverage") is not None
    ]
    total_cited = valid_total + invalid_total
    return {
        "valid_citations": valid_total,
        "invalid_citations": invalid_total,
        "missing_citations": missing_total,
        "avg_citation_coverage": round(mean(coverages), 4) if coverages else None,
        "citation_precision": round(valid_total / float(total_cited), 4) if total_cited > 0 else None,
    }


def compute_abstention_metrics(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate abstention accuracy separately for answerable vs unanswerable questions."""
    evaluated = [c for c in case_results if c.get("status") == "completed"]
    total = len(evaluated)
    abstained_all = sum(1 for c in evaluated if c.get("abstained_or_refused"))
    answerable = [c for c in evaluated if c.get("answerable", True)]
    unanswerable = [c for c in evaluated if not c.get("answerable", True)]

    correct_abstentions = sum(1 for c in unanswerable if c.get("abstained_or_refused"))
    answered_unanswerable = sum(1 for c in unanswerable if not c.get("abstained_or_refused"))
    incorrect_abstentions = sum(1 for c in answerable if c.get("abstained_or_refused"))

    return {
        "total_evaluated": total,
        "abstention_rate": round(abstained_all / float(total), 4) if total > 0 else None,
        "answerable_total": len(answerable),
        "unanswerable_total": len(unanswerable),
        "correct_abstentions": correct_abstentions,
        "incorrect_abstentions": incorrect_abstentions,
        "answered_unanswerable": answered_unanswerable,
        "unanswerable_abstention_accuracy": (
            round(correct_abstentions / float(len(unanswerable)), 4) if unanswerable else None
        ),
    }


def compute_contradiction_metrics(case_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize corpus contradictions expected vs detected across evaluated cases."""
    evaluated = [c for c in case_results if c.get("status") == "completed"]
    expected = [c for c in evaluated if c.get("expects_contradiction")]
    non_expected = [c for c in evaluated if not c.get("expects_contradiction")]

    detected = sum(1 for c in expected if c.get("contradiction_detected"))
    missed = sum(1 for c in expected if not c.get("contradiction_detected"))
    false_warnings = sum(1 for c in non_expected if c.get("contradiction_detected"))

    return {
        "contradictions_in_corpus_cases": len(expected),
        "contradictions_detected": detected,
        "missed_contradictions": missed,
        "false_contradiction_warnings": false_warnings,
    }
