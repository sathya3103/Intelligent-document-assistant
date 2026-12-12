"""Layered post-generation grounding verification and structured reliability reporting."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from src.embeddings.embedding_engine import EmbeddingEngine
from src.generation.llm_engine import LLMError, OllamaLLMEngine
from src.reliability.citation_validator import (
    CitationValidationResult,
    CitationValidator,
    split_sentences_preserving_citations,
)
from src.reliability.claim_extractor import ClaimExtractor, ExtractedClaim
from src.reliability.contradiction_detector import (
    ContradictionDetector,
    ContradictionReport,
    detect_polarity,
    extract_date_tokens,
    extract_quantities,
    extract_topic_terms,
)
from src.reliability.relevance_checker import (
    EvidenceAssessment,
    compute_normalized_term_overlap,
    expand_normalized_forms,
    extract_meaningful_terms,
)
from src.retrieval.models import RetrievedChunk
from src.utils.logging_config import get_logger

logger = get_logger("reliability.grounding")

VerificationLabel = Literal[
    "Supported",
    "Partially supported",
    "Unsupported",
    "Contradictory",
    "Unable to verify",
]

SCORE_METHODOLOGY_NOTE = (
    "Alignment score = fraction of meaningful claim terms matched lexically, morphologically, or via "
    "canonical concept equivalence against deduplicated retrieved passages, combined with exact "
    "number/code/month verification, local co-occurrence, and polarity checks. Citation coverage = "
    "proportion of extracted claims that possess both a valid retrieved citation and verified "
    "supporting evidence in the cited chunk(s). These metrics are deterministic heuristics — NOT "
    "calibrated probabilities — and neither lexical overlap nor cosine similarity alone proves entailment."
)


@dataclass(slots=True)
class ClaimVerificationResult:
    """Verification outcome for a single extracted factual claim."""

    claim: ExtractedClaim
    status: VerificationLabel
    supporting_chunk_ids: list[str]
    supporting_doc_names: list[str]
    lexical_overlap_score: float
    semantic_similarity: float | None = None
    missing_numbers_or_codes: list[str] = field(default_factory=list)
    contradiction_details: str | None = None
    rationale: str = ""


@dataclass(slots=True)
class ClaimSupportSummary:
    """Aggregate counts across claim verification labels."""

    total_claims: int = 0
    supported: int = 0
    partially_supported: int = 0
    unsupported: int = 0
    contradictory: int = 0
    unable_to_verify: int = 0


@dataclass(slots=True)
class ReliabilityReport:
    """Multi-dimensional reliability assessment separating retrieval, citations, claims, and conflicts."""

    retrieval_evidence_strength: Literal["strong", "moderate", "weak", "none"]
    citation_validity: CitationValidationResult
    claim_support: ClaimSupportSummary
    claim_results: list[ClaimVerificationResult]
    answer_faithfulness: VerificationLabel
    contradiction_status: ContradictionReport
    verification_latency_ms: float
    llm_verifier_used: bool = False
    llm_verifier_error: str | None = None
    score_methodology_note: str = SCORE_METHODOLOGY_NOTE


class GroundingChecker:
    """Evaluates generated answers against retrieved evidence using layered checks."""

    def __init__(
        self,
        citation_validator: CitationValidator | None = None,
        claim_extractor: ClaimExtractor | None = None,
        contradiction_detector: ContradictionDetector | None = None,
        embedding_engine: EmbeddingEngine | None = None,
        llm_engine: OllamaLLMEngine | None = None,
        use_semantic_similarity: bool = False,
        use_llm_verifier: bool = False,
    ) -> None:
        self.citation_validator = citation_validator or CitationValidator()
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.contradiction_detector = contradiction_detector or ContradictionDetector()
        self.embedding_engine = embedding_engine
        self.llm_engine = llm_engine
        self.use_semantic_similarity = use_semantic_similarity
        self.use_llm_verifier = use_llm_verifier

    def verify(
        self,
        answer_text: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        evidence_assessment: EvidenceAssessment | None = None,
        doc_metadata_map: dict[str, dict[str, Any]] | None = None,
        query: str | None = None,
    ) -> ReliabilityReport:
        """Run citation validation, claim extraction, grounding checks, and contradiction detection."""
        start = time.perf_counter()
        retrieval_strength = (
            evidence_assessment.evidence_strength
            if evidence_assessment is not None
            else ("moderate" if retrieved_chunks else "none")
        )

        citation_result = self.citation_validator.validate(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
            doc_metadata_map=doc_metadata_map,
        )
        contradiction_report = self.contradiction_detector.detect_document_conflicts(
            chunks=retrieved_chunks,
            doc_metadata_map=doc_metadata_map,
            query=query,
        )

        claims = self.claim_extractor.extract_claims(
            answer_text=answer_text,
            retrieved_chunks=retrieved_chunks,
        )

        if not retrieved_chunks:
            unable_results = [
                ClaimVerificationResult(
                    claim=self._with_status(claim, "Unable to verify"),
                    status="Unable to verify",
                    supporting_chunk_ids=[],
                    supporting_doc_names=[],
                    lexical_overlap_score=0.0,
                    rationale="No retrieved evidence chunks were available for verification.",
                )
                for claim in claims
            ]
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return ReliabilityReport(
                retrieval_evidence_strength=retrieval_strength,
                citation_validity=citation_result,
                claim_support=ClaimSupportSummary(
                    total_claims=len(unable_results),
                    unable_to_verify=len(unable_results),
                ),
                claim_results=unable_results,
                answer_faithfulness="Unable to verify",
                contradiction_status=contradiction_report,
                verification_latency_ms=elapsed,
            )

        semantic_scores = self._compute_semantic_similarities(claims, retrieved_chunks)

        claim_results: list[ClaimVerificationResult] = []
        for idx, claim in enumerate(claims):
            sem_sim = semantic_scores[idx] if idx < len(semantic_scores) else None
            result = self._verify_single_claim(
                claim=claim,
                retrieved_chunks=retrieved_chunks,
                semantic_similarity=sem_sim,
            )
            claim_results.append(result)

        llm_used = False
        llm_error: str | None = None
        if self.use_llm_verifier and self.llm_engine is not None and claim_results:
            claim_results, llm_used, llm_error = self._apply_optional_llm_verifier(
                claim_results=claim_results,
                retrieved_chunks=retrieved_chunks,
            )

        summary = self._summarize_claims(claim_results)
        if claim_results:
            invalid_pairs = {
                (c.doc_name.strip().lower(), c.page_number)
                for c in citation_result.invalid_citations
            }
            grounded_cited = sum(
                1
                for r in claim_results
                if r.claim.associated_citations
                and r.claim.supporting_chunk_ids
                and all(
                    (doc.strip().lower(), page) not in invalid_pairs
                    for doc, page in r.claim.associated_citations
                )
                and (set(r.supporting_chunk_ids) & set(r.claim.supporting_chunk_ids))
                and r.status in ("Supported", "Partially supported")
            )
            citation_result.citation_coverage = round(
                grounded_cited / float(len(claim_results)), 3
            )

        faithfulness = self._determine_overall_faithfulness(
            claim_results=claim_results,
            citation_result=citation_result,
            contradiction_report=contradiction_report,
            answer_text=answer_text,
        )

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return ReliabilityReport(
            retrieval_evidence_strength=retrieval_strength,
            citation_validity=citation_result,
            claim_support=summary,
            claim_results=claim_results,
            answer_faithfulness=faithfulness,
            contradiction_status=contradiction_report,
            verification_latency_ms=elapsed,
            llm_verifier_used=llm_used,
            llm_verifier_error=llm_error,
        )

    def _verify_single_claim(
        self,
        claim: ExtractedClaim,
        retrieved_chunks: Sequence[RetrievedChunk],
        semantic_similarity: float | None,
    ) -> ClaimVerificationResult:
        # Use cited chunks if valid; otherwise search across all retrieved chunks
        if claim.supporting_chunk_ids:
            cited_set = set(claim.supporting_chunk_ids)
            evidence_pool = [c for c in retrieved_chunks if c.chunk_id in cited_set]
        else:
            evidence_pool = list(retrieved_chunks)

        # Deduplicate repeated sentences across overlapping chunks so duplicated text is not double-counted
        seen_sent_norms: set[str] = set()
        chunk_unique_texts: list[tuple[RetrievedChunk, str]] = []
        unique_sentences: list[tuple[RetrievedChunk, str]] = []
        for chunk in evidence_pool:
            chunk_sents = split_sentences_preserving_citations(chunk.text) or [chunk.text]
            kept_for_chunk: list[str] = []
            for sent in chunk_sents:
                norm = re.sub(r"\s+", " ", sent.lower().strip())
                if not norm or norm in seen_sent_norms:
                    continue
                seen_sent_norms.add(norm)
                kept_for_chunk.append(sent)
                unique_sentences.append((chunk, sent))
            chunk_unique_texts.append((chunk, " ".join(kept_for_chunk)))

        claim_terms = extract_meaningful_terms(claim.claim_text)
        claim_topics = extract_topic_terms(claim.claim_text)
        claim_topic_forms = expand_normalized_forms(claim_topics)
        claim_quantities = extract_quantities(claim.claim_text)
        claim_months = extract_date_tokens(claim.claim_text)
        claim_polarity = detect_polarity(claim.claim_text)

        # Score each chunk using only its non-duplicate sentences (falling back to chunk.text only if empty pool)
        scored_chunks: list[tuple[RetrievedChunk, float]] = []
        for chunk, unique_txt in chunk_unique_texts:
            if not unique_txt.strip():
                scored_chunks.append((chunk, 0.0))
                continue
            chunk_terms = extract_meaningful_terms(unique_txt)
            overlap = compute_normalized_term_overlap(claim_terms, chunk_terms)
            scored_chunks.append((chunk, overlap))
        scored_chunks.sort(key=lambda item: item[1], reverse=True)

        dedup_evidence_text = " ".join(sent for _, sent in unique_sentences)
        if not dedup_evidence_text.strip():
            dedup_evidence_text = " ".join(c.text for c in evidence_pool)
        combined_terms = extract_meaningful_terms(dedup_evidence_text)
        combined_overlap = compute_normalized_term_overlap(claim_terms, combined_terms)
        best_chunk_overlap = round(scored_chunks[0][1], 3) if scored_chunks else 0.0
        effective_overlap = max(combined_overlap, best_chunk_overlap)

        # 1. Check exact numerical, code, and month verification against deduplicated evidence
        all_quantities_in_pool = extract_quantities(dedup_evidence_text)
        all_months_in_pool = extract_date_tokens(dedup_evidence_text)
        missing_nums = sorted(claim_quantities - all_quantities_in_pool)
        missing_months = sorted(claim_months - all_months_in_pool)
        missing_exact = missing_nums + [m for m in missing_months if m not in missing_nums]

        # Ensure any claimed quantity/date actually co-occurs with topic support inside a local chunk
        cooccurrence_ok = True
        if not missing_exact and (claim_quantities or claim_months):
            cooccurrence_ok = False
            for chunk in evidence_pool:
                c_qtys = extract_quantities(chunk.text)
                c_months = extract_date_tokens(chunk.text)
                if (claim_quantities <= c_qtys) and (claim_months <= c_months):
                    c_overlap = compute_normalized_term_overlap(
                        claim_terms, extract_meaningful_terms(chunk.text)
                    )
                    if c_overlap >= 0.35 or (
                        bool(claim_topic_forms & expand_normalized_forms(extract_topic_terms(chunk.text)))
                    ):
                        cooccurrence_ok = True
                        break
            if not cooccurrence_ok and combined_overlap >= 0.65:
                # Allow multi-chunk synthesis when quantities & dates span chunks, each anchored by >=1 claim topic
                all_quant_chunks_ok = all(
                    any(
                        q in extract_quantities(c.text)
                        and compute_normalized_term_overlap(claim_topics, extract_topic_terms(c.text)) > 0.0
                        for c in evidence_pool
                    )
                    for q in claim_quantities
                )
                all_month_chunks_ok = all(
                    any(
                        m in extract_date_tokens(c.text)
                        and compute_normalized_term_overlap(claim_topics, extract_topic_terms(c.text)) > 0.0
                        for c in evidence_pool
                    )
                    for m in claim_months
                )
                cooccurrence_ok = all_quant_chunks_ok and all_month_chunks_ok

        contradiction_detail: str | None = None
        if missing_exact:
            for chunk in retrieved_chunks:
                chunk_topics = extract_topic_terms(chunk.text)
                chunk_topic_forms = expand_normalized_forms(chunk_topics)
                chunk_quantities = extract_quantities(chunk.text)
                chunk_months = extract_date_tokens(chunk.text)
                matched_topic_terms = sorted(
                    t for t in claim_topics if expand_normalized_forms({t}) & chunk_topic_forms
                )
                topic_ratio = (
                    len(matched_topic_terms) / float(len(claim_topics)) if claim_topics else 0.0
                )
                num_conflict = bool(missing_nums and chunk_quantities and (set(missing_nums) != chunk_quantities))
                date_conflict = bool(missing_months and chunk_months and (set(missing_months) != chunk_months))
                if len(matched_topic_terms) >= 2 and topic_ratio >= 0.4 and (num_conflict or date_conflict):
                    actual_vals = sorted(chunk_quantities) if num_conflict else sorted(chunk_months)
                    contradiction_detail = (
                        f"Claim states value(s) {missing_exact} on topic ({', '.join(matched_topic_terms[:4])}), "
                        f"contradicting [{chunk.doc_name}, p. {chunk.page_number}] which states {actual_vals}."
                    )
                    break

        # 2. Check polarity contradiction against retrieved evidence
        if contradiction_detail is None and claim_polarity is not None:
            for chunk in evidence_pool:
                chunk_topics = extract_topic_terms(chunk.text)
                chunk_topic_forms = expand_normalized_forms(chunk_topics)
                chunk_polarity = detect_polarity(chunk.text)
                matched_topic_terms = sorted(
                    t for t in claim_topics if expand_normalized_forms({t}) & chunk_topic_forms
                )
                if (
                    len(matched_topic_terms) >= 2
                    and chunk_polarity is not None
                    and chunk_polarity != claim_polarity
                ):
                    contradiction_detail = (
                        f"Claim polarity ({claim_polarity}) conflicts with [{chunk.doc_name}, p. {chunk.page_number}] "
                        f"({chunk_polarity}) on topic ({', '.join(matched_topic_terms[:4])})."
                    )
                    break

        supporting_chunks = [c for c, score in scored_chunks if score >= 0.2]
        if not supporting_chunks and effective_overlap > 0:
            best_fallback = max(
                evidence_pool,
                key=lambda c: compute_normalized_term_overlap(
                    claim_terms, extract_meaningful_terms(c.text)
                ),
                default=None,
            )
            if best_fallback is not None:
                supporting_chunks = [best_fallback]
        supp_ids = [c.chunk_id for c in supporting_chunks]
        supp_docs = list(dict.fromkeys(c.doc_name for c in supporting_chunks))

        # Invalid citations present on this claim without valid matches
        has_invalid_citation = bool(claim.associated_citations) and not claim.supporting_chunk_ids
        retrieved_doc_names = {c.doc_name.strip().lower() for c in retrieved_chunks}
        cited_doc_in_retrieved = any(
            doc.strip().lower() in retrieved_doc_names
            for doc, _ in claim.associated_citations
        )
        semantically_supported = (
            semantic_similarity is not None
            and semantic_similarity >= 0.55
            and effective_overlap >= 0.25
        )

        status: VerificationLabel
        rationale: str
        if contradiction_detail is not None:
            status = "Contradictory"
            rationale = contradiction_detail
        elif missing_exact:
            status = "Unsupported"
            rationale = (
                f"Claim includes unverified numeric/date/code value(s) {missing_exact} "
                "absent from retrieved evidence."
            )
        elif not cooccurrence_ok:
            status = "Partially supported"
            rationale = (
                "Claim numbers or dates do not co-occur with the claimed subject within the same "
                "supporting passage."
            )
        elif has_invalid_citation:
            if cited_doc_in_retrieved and effective_overlap >= 0.35:
                status = "Partially supported"
                rationale = (
                    "Claim text aligns with retrieved evidence, but its cited page number does not match "
                    "retrieved chunk pagination metadata."
                )
            elif not cited_doc_in_retrieved:
                status = "Unsupported"
                rationale = (
                    "Claim citation references an unretrieved/fabricated document not present in context."
                )
            else:
                status = "Unsupported"
                rationale = "Claim citation is invalid and text lacks sufficient support."
        elif effective_overlap >= 0.50 or semantically_supported:
            if not claim.associated_citations:
                status = "Partially supported"
                rationale = (
                    f"Content matches retrieved chunks (alignment={effective_overlap:.2f}), "
                    "but inline citation is missing."
                )
            else:
                status = "Supported"
                rationale = (
                    f"Verified against cited chunk(s) {supp_ids} "
                    f"(alignment={effective_overlap:.2f})."
                )
        elif effective_overlap >= 0.25:
            status = "Partially supported"
            rationale = (
                f"Only partial evidence matched (alignment={effective_overlap:.2f}); "
                "some details may be unverified."
            )
        else:
            status = "Unsupported"
            rationale = (
                f"Insufficient evidence match in retrieved passages (alignment={effective_overlap:.2f})."
            )

        updated_claim = self._with_status(claim, status)
        return ClaimVerificationResult(
            claim=updated_claim,
            status=status,
            supporting_chunk_ids=supp_ids,
            supporting_doc_names=supp_docs,
            lexical_overlap_score=effective_overlap,
            semantic_similarity=semantic_similarity,
            missing_numbers_or_codes=missing_exact,
            contradiction_details=contradiction_detail,
            rationale=rationale,
        )

    def _compute_semantic_similarities(
        self,
        claims: Sequence[ExtractedClaim],
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> list[float | None]:
        if (
            not self.use_semantic_similarity
            or self.embedding_engine is None
            or not claims
            or not retrieved_chunks
        ):
            return [None] * len(claims)

        try:
            claim_vecs = np.asarray(
                self.embedding_engine.embed_texts([c.claim_text for c in claims]),
                dtype=np.float32,
            )
            chunk_vecs = np.asarray(
                self.embedding_engine.embed_texts([ch.text for ch in retrieved_chunks]),
                dtype=np.float32,
            )
            sims: list[float | None] = []
            for idx in range(len(claims)):
                dots = np.dot(chunk_vecs, claim_vecs[idx])
                sims.append(round(float(max(0.0, min(1.0, float(np.max(dots))))), 3))
            return sims
        except Exception as err:
            logger.warning("Optional semantic grounding check skipped (%s).", err)
            return [None] * len(claims)

    def _apply_optional_llm_verifier(
        self,
        claim_results: list[ClaimVerificationResult],
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> tuple[list[ClaimVerificationResult], bool, str | None]:
        """Optional Ollama claim verification; disabled by default and degrades safely on error."""
        if self.llm_engine is None:
            return claim_results, False, "No LLM engine configured."

        context_excerpt = "\n".join(
            f"[{c.doc_name}, p. {c.page_number}]: {c.text[:400]}" for c in retrieved_chunks[:4]
        )
        claims_block = "\n".join(
            f"{r.claim.claim_id}: {r.claim.claim_text}" for r in claim_results
        )
        prompt = (
            "Verify each claim strictly against the context. Return ONLY valid JSON mapping "
            "claim_id to one of: Supported, Partially supported, Unsupported, Contradictory.\n\n"
            f"CONTEXT:\n{context_excerpt}\n\nCLAIMS:\n{claims_block}"
        )

        try:
            res = self.llm_engine.generate(
                prompt=prompt,
                system_prompt="You are a strict factual verification judge. Output JSON only.",
                temperature=0.0,
                num_predict=256,
            )
            parsed = json.loads(res.text.strip().strip("`").lstrip("json").strip())
            if not isinstance(parsed, dict):
                return claim_results, False, "LLM verifier did not return a JSON object."
        except (LLMError, ValueError, TypeError) as err:
            reason = f"Optional LLM verifier unavailable/failed ({err}); deterministic checks retained."
            logger.warning(reason)
            return claim_results, False, reason

        allowed = {"Supported", "Partially supported", "Unsupported", "Contradictory"}
        updated: list[ClaimVerificationResult] = []
        for item in claim_results:
            verdict = parsed.get(item.claim.claim_id)
            # Never let LLM upgrade a claim that failed deterministic number/contradiction checks
            if (
                isinstance(verdict, str)
                and verdict in allowed
                and item.status != "Contradictory"
                and not item.missing_numbers_or_codes
            ):
                item = ClaimVerificationResult(
                    claim=self._with_status(item.claim, verdict),
                    status=verdict,  # type: ignore[arg-type]
                    supporting_chunk_ids=item.supporting_chunk_ids,
                    supporting_doc_names=item.supporting_doc_names,
                    lexical_overlap_score=item.lexical_overlap_score,
                    semantic_similarity=item.semantic_similarity,
                    missing_numbers_or_codes=item.missing_numbers_or_codes,
                    contradiction_details=item.contradiction_details,
                    rationale=f"{item.rationale} [LLM verifier: {verdict}]",
                )
            updated.append(item)
        return updated, True, None

    @staticmethod
    def _with_status(claim: ExtractedClaim, status: str) -> ExtractedClaim:
        return ExtractedClaim(
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            raw_sentence=claim.raw_sentence,
            associated_citations=list(claim.associated_citations),
            supporting_documents=list(claim.supporting_documents),
            supporting_chunk_ids=list(claim.supporting_chunk_ids),
            verification_status=status,
        )

    @staticmethod
    def _summarize_claims(results: Sequence[ClaimVerificationResult]) -> ClaimSupportSummary:
        return ClaimSupportSummary(
            total_claims=len(results),
            supported=sum(1 for r in results if r.status == "Supported"),
            partially_supported=sum(1 for r in results if r.status == "Partially supported"),
            unsupported=sum(1 for r in results if r.status == "Unsupported"),
            contradictory=sum(1 for r in results if r.status == "Contradictory"),
            unable_to_verify=sum(1 for r in results if r.status == "Unable to verify"),
        )

    @staticmethod
    def _determine_overall_faithfulness(
        claim_results: Sequence[ClaimVerificationResult],
        citation_result: CitationValidationResult,
        contradiction_report: ContradictionReport,
        answer_text: str,
    ) -> VerificationLabel:
        if not claim_results:
            lowered = answer_text.lower()
            if "insufficient evidence" in lowered or "cannot answer" in lowered:
                return "Unable to verify"
            return "Unable to verify"

        statuses = [r.status for r in claim_results]
        if any(s == "Contradictory" for s in statuses):
            return "Contradictory"

        # If documents contradict each other and the answer fails to acknowledge disagreement
        if contradiction_report.has_contradictions:
            lowered = answer_text.lower()
            acknowledges_conflict = any(
                cue in lowered
                for cue in ("conflict", "contradict", "disagree", "whereas", "however", "differ")
            )
            if not acknowledges_conflict:
                return "Contradictory"

        if all(s == "Supported" for s in statuses) and citation_result.is_valid:
            return "Supported"
        if all(s == "Unsupported" for s in statuses):
            return "Unsupported"
        if any(s in ("Supported", "Partially supported") for s in statuses):
            return "Partially supported"
        return "Unsupported"
