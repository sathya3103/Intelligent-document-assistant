"""Pre-generation retrieval evidence sufficiency gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

from src.retrieval.models import RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
        "for", "from", "had", "has", "have", "how", "i", "in", "into", "is", "it", "its", "may",
        "me", "might", "my", "of", "on", "or", "our", "per", "should", "tell", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "those", "to", "us", "was", "we",
        "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would",
        "you", "your", "explain", "describe", "compare", "summarize", "give", "please",
        "stated", "mentioned", "according", "notes", "indicates", "states", "specifies",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

_IRREGULAR_LEMMAS: dict[str, str] = {
    "achieved": "achiev",
    "achieves": "achiev",
    "achieving": "achiev",
    "achieve": "achiev",
    "achievement": "achiev",
    "allocated": "allocat",
    "allocates": "allocat",
    "allocating": "allocat",
    "allocate": "allocat",
    "allocation": "allocat",
    "consumption": "consum",
    "consume": "consum",
    "consumed": "consum",
    "consuming": "consum",
    "reduction": "reduc",
    "reduce": "reduc",
    "reduces": "reduc",
    "reduced": "reduc",
    "reducing": "reduc",
    "segregation": "segregat",
    "segregate": "segregat",
    "segregated": "segregat",
    "implementation": "implement",
    "implement": "implement",
    "implemented": "implement",
    "completion": "complet",
    "complete": "complet",
    "completed": "complet",
    "completing": "complet",
    "coordinator": "coordinat",
    "coordinated": "coordinat",
}

_CONCEPT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"budget", "funding", "allocat", "expenditure", "spend", "spent", "cost", "costs"}),
    frozenset({"target", "goal", "goals", "objective", "objectives", "aim", "aims", "aimed"}),
    frozenset({"deadline", "timeline", "timeframe", "due", "achiev", "complet", "finish", "finished", "target"}),
    frozenset({"electricity", "power", "energy"}),
    frozenset({"consum", "usage", "use", "used"}),
    frozenset({"reduc", "cut", "cuts", "decrease", "decreased", "lower", "lowered", "lowering"}),
    frozenset({"launch", "launched", "start", "started", "began", "begin", "commenced", "initiated"}),
    frozenset({"employee", "employees", "staff", "personnel", "workers"}),
    frozenset({"annual", "yearly"}),
)

_TOKEN_TO_CONCEPTS: dict[str, set[str]] = {}
for _idx, _grp in enumerate(_CONCEPT_GROUPS):
    _tag = f"__concept_{_idx}__"
    for _w in _grp:
        _TOKEN_TO_CONCEPTS.setdefault(_w, set()).add(_tag)


def normalize_term_stem(term: str) -> str:
    """Return a conservative morphological stem/lemma for lowercase alphanumeric terms."""
    t = term.lower().strip()
    if not t or t.isdigit() or len(t) <= 3:
        return t
    if t in _IRREGULAR_LEMMAS:
        return _IRREGULAR_LEMMAS[t]
    for suffix in ("ation", "ition", "ment", "ness", "ings", "ing", "ied", "ies", "ed", "es", "ly"):
        if t.endswith(suffix) and (len(t) - len(suffix)) >= 3:
            stem = t[: -len(suffix)]
            if suffix in ("ies", "ied"):
                return stem + "y"
            return _IRREGULAR_LEMMAS.get(stem, stem)
    if t.endswith("s") and not t.endswith("ss") and len(t) >= 5:
        return _IRREGULAR_LEMMAS.get(t[:-1], t[:-1])
    return t


def expand_normalized_forms(terms: set[str]) -> set[str]:
    """Expand meaningful terms with conservative stems and canonical concept tags."""
    expanded: set[str] = set()
    for term in terms:
        expanded.add(term)
        stem = normalize_term_stem(term)
        expanded.add(stem)
        for tag in _TOKEN_TO_CONCEPTS.get(term, ()):
            expanded.add(tag)
        for tag in _TOKEN_TO_CONCEPTS.get(stem, ()):
            expanded.add(tag)
    return expanded


def compute_normalized_term_overlap(
    claim_terms: set[str],
    evidence_terms: set[str],
) -> float:
    """Measure proportion of claim terms matched lexically, morphologically, or by concept equivalence."""
    if not claim_terms:
        return 0.0
    evidence_expanded = expand_normalized_forms(evidence_terms)
    matched = 0
    for term in claim_terms:
        forms = expand_normalized_forms({term})
        if forms & evidence_expanded:
            matched += 1
    return round(matched / float(len(claim_terms)), 3)


def extract_meaningful_terms(text: str) -> set[str]:
    """Return lowercase non-stopword terms of length >= 2."""
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


@dataclass(slots=True)
class EvidenceAssessment:
    """Measurable pre-generation retrieval evidence assessment (separate from faithfulness)."""

    is_sufficient: bool
    evidence_strength: Literal["strong", "moderate", "weak", "none"]
    passing_chunks: list[RetrievedChunk]
    max_cosine_similarity: float | None
    max_bm25_score: float | None
    query_term_coverage: float
    reason: str
    missing_info_hint: str


class RelevanceChecker:
    """Evaluates whether retrieved chunks provide sufficient evidence to invoke generation."""

    def __init__(
        self,
        similarity_threshold: float = 0.25,
        min_bm25_score: float = 0.4,
        min_term_coverage: float = 0.2,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.min_bm25_score = min_bm25_score
        self.min_term_coverage = min_term_coverage

    def assess(self, query: str, chunks: Sequence[RetrievedChunk]) -> EvidenceAssessment:
        """Assess retrieval sufficiency using cosine similarity, BM25 score, and term coverage."""
        if not chunks:
            return EvidenceAssessment(
                is_sufficient=False,
                evidence_strength="none",
                passing_chunks=[],
                max_cosine_similarity=None,
                max_bm25_score=None,
                query_term_coverage=0.0,
                reason="No matching document passages were retrieved for this question.",
                missing_info_hint=(
                    "Upload or index documents covering this topic, or rephrase using terms "
                    "present in your uploaded files."
                ),
            )

        query_terms = extract_meaningful_terms(query)
        combined_text = " ".join(chunk.text for chunk in chunks)
        context_terms = extract_meaningful_terms(combined_text)
        term_coverage = (
            compute_normalized_term_overlap(query_terms, context_terms)
            if query_terms
            else 1.0
        )

        cos_sims = [c.cosine_similarity for c in chunks if c.cosine_similarity is not None]
        bm25_scores = [c.bm25_score for c in chunks if c.bm25_score is not None]
        max_cos = max(cos_sims) if cos_sims else None
        max_bm25 = max(bm25_scores) if bm25_scores else None

        passing: list[RetrievedChunk] = []
        for chunk in chunks:
            if chunk.cosine_similarity is not None:
                if chunk.cosine_similarity >= self.similarity_threshold:
                    passing.append(chunk)
            elif chunk.bm25_score is not None and chunk.bm25_score >= self.min_bm25_score:
                passing.append(chunk)
            elif chunk.rerank_score is not None and chunk.rerank_score > 0.0:
                passing.append(chunk)

        if not passing:
            sim_str = f"{max_cos:.3f}" if max_cos is not None else "n/a"
            return EvidenceAssessment(
                is_sufficient=False,
                evidence_strength="weak",
                passing_chunks=[],
                max_cosine_similarity=max_cos,
                max_bm25_score=max_bm25,
                query_term_coverage=round(term_coverage, 3),
                reason=(
                    f"Retrieved passages scored below the minimum relevance threshold "
                    f"(max cosine similarity={sim_str}, threshold={self.similarity_threshold:.2f})."
                ),
                missing_info_hint=(
                    "The uploaded documents do not appear to address this specific topic. "
                    "Please upload a document containing the relevant subject matter."
                ),
            )

        # Guard against borderline vector noise with zero meaningful term overlap
        strong_semantic = max_cos is not None and max_cos >= (self.similarity_threshold + 0.15)
        if query_terms and term_coverage < self.min_term_coverage and not strong_semantic:
            return EvidenceAssessment(
                is_sufficient=False,
                evidence_strength="weak",
                passing_chunks=[],
                max_cosine_similarity=max_cos,
                max_bm25_score=max_bm25,
                query_term_coverage=round(term_coverage, 3),
                reason=(
                    f"Retrieved passages have low query term coverage ({term_coverage:.2f}) and "
                    f"insufficient semantic match (max cosine similarity={max_cos or 0.0:.3f})."
                ),
                missing_info_hint=(
                    f"Key terms from your question ({', '.join(sorted(query_terms)[:5])}) "
                    "were not adequately covered in the indexed documents."
                ),
            )

        if (max_cos is not None and max_cos >= 0.55) or (
            max_bm25 is not None and max_bm25 >= 2.0 and term_coverage >= 0.5
        ):
            strength: Literal["strong", "moderate", "weak", "none"] = "strong"
        else:
            strength = "moderate"

        return EvidenceAssessment(
            is_sufficient=True,
            evidence_strength=strength,
            passing_chunks=passing,
            max_cosine_similarity=max_cos,
            max_bm25_score=max_bm25,
            query_term_coverage=round(term_coverage, 3),
            reason=(
                f"Retrieved {len(passing)} relevant chunk(s) "
                f"(evidence strength={strength}, term coverage={term_coverage:.2f})."
            ),
            missing_info_hint="",
        )
