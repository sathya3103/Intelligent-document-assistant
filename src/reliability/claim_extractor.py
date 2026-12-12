"""Deterministic factual claim extraction from generated RAG responses."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from src.reliability.citation_validator import (
    is_factual_sentence,
    normalize_sentences_with_attributions,
)
from src.retrieval.models import RetrievedChunk

_CITATION_PATTERN = re.compile(r"\[([^,\[\]]+?),\s*p\.?\s*(\d+)\]", re.IGNORECASE)
_CLAUSE_CONJ_RE = re.compile(r",\s+(?:and|but|while|whereas|however)\s+", re.IGNORECASE)
_FINITE_OR_AUX_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|will|would|should|shall|must|can|could|may|might|"
    r"allocated|launched|uses|use|used|provides|requires|reduces|reduce|reduced|achieved|achieve|"
    r"completed|complete|receives|receive|expires|costs|includes|applies|remains|allows|prohibits)\b",
    re.IGNORECASE,
)
_ANAPHORIC_START_RE = re.compile(r"^(?:it|this|that|they|these|those)\b\s+(.+)$", re.IGNORECASE)
_MODAL_START_RE = re.compile(
    r"^(?:is|are|was|were|has|have|had|will|would|should|shall|must|can|could|may|might)\b",
    re.IGNORECASE,
)
_MAIN_VERB_SPLIT_RE = re.compile(
    r"\s+\b(?:is|are|was|were|has|have|had|will|would|should|shall|must|can|could|may|might|"
    r"allocated|launched|uses|provides|requires|reduces|receives|costs|includes|sets|targets|aims)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ExtractedClaim:
    """Individual factual statement extracted from an LLM answer."""

    claim_id: str
    claim_text: str
    raw_sentence: str
    associated_citations: list[tuple[str, int]] = field(default_factory=list)
    supporting_documents: list[str] = field(default_factory=list)
    supporting_chunk_ids: list[str] = field(default_factory=list)
    verification_status: str = "Unable to verify"


def _extract_subject_prefix(left_clause: str) -> str | None:
    """Extract the grammatical subject noun phrase from a clause when available."""
    stripped = _CITATION_PATTERN.sub("", left_clause).strip().rstrip(",;.")
    match = _MAIN_VERB_SPLIT_RE.search(stripped)
    if not match or match.start() < 2:
        return None
    subject = stripped[: match.start()].strip()
    if len(re.findall(r"[A-Za-z0-9]+", subject)) >= 2:
        return subject
    return None


def _split_compound_clauses(sentence: str) -> list[tuple[str, str]]:
    """Split multi-clause factual sentences into atomic (raw_clause, resolved_claim_text) pairs.

    Preserves value/unit/date-to-entity bindings by resolving leading anaphoric pronouns
    ('it', 'this', 'they') or elliptical predicates against the preceding clause's subject.
    Avoids splitting comma-separated item lists lacking an independent verb.
    """
    segments: list[tuple[str, str]] = []
    semi_parts = [part.strip() for part in sentence.split(";") if part.strip()]

    for semi in semi_parts:
        pieces = _CLAUSE_CONJ_RE.split(semi)
        if len(pieces) != 2:
            segments.append((semi, _CITATION_PATTERN.sub("", semi).strip().rstrip(".,;")))
            continue

        left_raw, right_raw = pieces[0].strip(), pieces[1].strip()
        left_clean = _CITATION_PATTERN.sub("", left_raw).strip().rstrip(".,;")
        right_clean = _CITATION_PATTERN.sub("", right_raw).strip().rstrip(".,;")

        left_words = re.findall(r"[A-Za-z0-9]+", left_clean)
        right_words = re.findall(r"[A-Za-z0-9]+", right_clean)

        # Split only when both clauses express substantial propositions and right has a verb
        if (
            len(left_words) < 4
            or len(right_words) < 4
            or not _FINITE_OR_AUX_RE.search(left_clean)
            or not _FINITE_OR_AUX_RE.search(right_clean)
        ):
            segments.append((semi, _CITATION_PATTERN.sub("", semi).strip().rstrip(".,;")))
            continue

        subject_prefix = _extract_subject_prefix(left_clean)
        resolved_right = right_clean
        anaphor = _ANAPHORIC_START_RE.match(right_clean)
        if anaphor and subject_prefix:
            resolved_right = f"{subject_prefix} {anaphor.group(1).strip()}"
        elif _MODAL_START_RE.match(right_clean) and subject_prefix:
            resolved_right = f"{subject_prefix} {right_clean}"

        segments.append((left_raw, left_clean))
        segments.append((right_raw, resolved_right))

    return segments


class ClaimExtractor:
    """Breaks generated answers into individual factual claims mapped to retrieved chunks."""

    def extract_claims(
        self,
        answer_text: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> list[ExtractedClaim]:
        """Extract factual claims while ignoring conversational filler and refusal headers."""
        sentences = normalize_sentences_with_attributions(answer_text)
        claims: list[ExtractedClaim] = []
        counter = 1

        for sentence in sentences:
            if not is_factual_sentence(sentence):
                continue

            sentence_cites = [
                (doc.strip(), int(page)) for doc, page in _CITATION_PATTERN.findall(sentence)
            ]

            for raw_clause, resolved_clean in _split_compound_clauses(sentence):
                clause_cites = [
                    (doc.strip(), int(page)) for doc, page in _CITATION_PATTERN.findall(raw_clause)
                ]
                active_cites = clause_cites or sentence_cites
                clean_claim = resolved_clean.strip().rstrip(".,;")
                word_count = len(re.findall(r"[A-Za-z0-9]+", clean_claim))
                has_digit = bool(re.search(r"\d", clean_claim))
                if word_count < 3 and not (has_digit and word_count >= 2):
                    continue

                matched_docs: list[str] = []
                matched_chunk_ids: list[str] = []
                for ref_doc, ref_page in active_cites:
                    for chunk in retrieved_chunks:
                        if (
                            chunk.doc_name.strip().lower() == ref_doc.lower()
                            and chunk.page_number == ref_page
                        ):
                            if chunk.doc_name not in matched_docs:
                                matched_docs.append(chunk.doc_name)
                            if chunk.chunk_id not in matched_chunk_ids:
                                matched_chunk_ids.append(chunk.chunk_id)

                claims.append(
                    ExtractedClaim(
                        claim_id=f"CLM-{counter:02d}",
                        claim_text=clean_claim,
                        raw_sentence=raw_clause,
                        associated_citations=active_cites,
                        supporting_documents=matched_docs,
                        supporting_chunk_ids=matched_chunk_ids,
                        verification_status="Pending",
                    )
                )
                counter += 1

        return claims
