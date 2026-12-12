"""End-to-end grounded answer generation orchestrating retrieval, sufficiency, Ollama, and citations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from config import AppConfig
from src.generation.llm_engine import (
    LLMConnectionError,
    LLMError,
    OllamaLLMEngine,
)
from src.generation.prompt_templates import (
    build_rag_messages,
    contextualize_followup_query,
    extract_citations_from_text,
)
from src.reliability.grounding_checker import GroundingChecker, ReliabilityReport
from src.reliability.relevance_checker import EvidenceAssessment, RelevanceChecker
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalStrategy
from src.retrieval.models import RetrievalResponse, RetrievedChunk
from src.utils.logging_config import get_logger
from src.vectorstore.document_registry import DocumentRegistry

logger = get_logger("generation.answer_generator")

_REFUSAL_PHRASES = (
    "insufficient evidence",
    "cannot be determined from the available documents",
    "does not contain enough information",
    "not mentioned in the provided",
    "not provided in the retrieved",
)


@dataclass(slots=True)
class CitationItem:
    """Verified or supporting passage reference attached to a generated answer."""

    doc_name: str
    page_number: int
    chunk_id: str
    section_heading: str | None
    excerpt: str
    source_location: str
    score: float
    cited_in_text: bool = True
    verified_in_context: bool = True
    page_numbering_note: str | None = None


@dataclass(slots=True)
class GeneratedAnswer:
    """Complete RAG response with answer text, verified citations, latency, and diagnostics."""

    question: str
    effective_query: str
    answer: str
    citations: list[CitationItem]
    retrieved_chunks: list[RetrievedChunk]
    retrieval_response: RetrievalResponse
    evidence_assessment: EvidenceAssessment
    insufficient_evidence: bool
    llm_called: bool
    ollama_available: bool
    retrieval_latency_ms: float
    generation_latency_ms: float
    model_name: str
    retrieval_strategy: str
    error_message: str | None = None
    fabricated_citations_detected: list[str] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reliability_report: ReliabilityReport | None = None
    original_answer: str | None = None
    correction_attempted: bool = False
    correction_applied: bool = False
    abstained: bool = False
    verification_latency_ms: float = 0.0


class AnswerGenerator:
    """Connects HybridRetriever, RelevanceChecker, and OllamaLLMEngine."""

    def __init__(
        self,
        config: AppConfig,
        retriever: HybridRetriever,
        llm_engine: OllamaLLMEngine | None = None,
        relevance_checker: RelevanceChecker | None = None,
        registry: DocumentRegistry | None = None,
        grounding_checker: GroundingChecker | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.llm_engine = llm_engine or OllamaLLMEngine(
            base_url=config.ollama_base_url,
            model=config.ollama_model,
            temperature=config.llm_temperature,
            top_p=config.llm_top_p,
            num_predict=config.llm_max_tokens,
            num_ctx=config.llm_num_ctx,
            timeout_seconds=config.llm_timeout_seconds,
        )
        self.relevance_checker = relevance_checker or RelevanceChecker(
            similarity_threshold=config.similarity_threshold,
            min_term_coverage=config.min_term_coverage,
        )
        self.registry = registry
        self.grounding_checker = grounding_checker or GroundingChecker(
            embedding_engine=getattr(retriever, "embedding_engine", None),
            llm_engine=self.llm_engine if config.use_llm_verifier else None,
            use_semantic_similarity=config.use_semantic_grounding,
            use_llm_verifier=config.use_llm_verifier,
        )

    def generate_answer(
        self,
        question: str,
        chat_history: Sequence[dict[str, str]] | None = None,
        strategy: RetrievalStrategy | None = None,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        use_mmr: bool | None = None,
        mmr_lambda: float | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        model: str | None = None,
    ) -> GeneratedAnswer:
        """Execute full RAG pipeline: retrieve -> gate -> prompt -> generate -> map citations."""
        cleaned_question = question.strip()
        active_strategy: RetrievalStrategy = strategy or self.config.retrieval_strategy
        active_model = model or self.llm_engine.model

        effective_query = contextualize_followup_query(cleaned_question, chat_history)
        retrieval_response = self.retriever.retrieve(
            query=effective_query,
            top_k=top_k,
            strategy=active_strategy,
            doc_ids=doc_ids,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
        )

        assessment = self.relevance_checker.assess(effective_query, retrieval_response.results)
        if not assessment.is_sufficient:
            refusal = (
                "I cannot answer this question reliably from the currently indexed documents.\n\n"
                f"**Reason:** {assessment.reason}\n\n"
                f"**What is missing:** {assessment.missing_info_hint}"
            )
            return GeneratedAnswer(
                question=cleaned_question,
                effective_query=effective_query,
                answer=refusal,
                citations=[],
                retrieved_chunks=retrieval_response.results,
                retrieval_response=retrieval_response,
                evidence_assessment=assessment,
                insufficient_evidence=True,
                llm_called=False,
                ollama_available=True,
                retrieval_latency_ms=retrieval_response.latency_ms,
                generation_latency_ms=0.0,
                model_name=active_model,
                retrieval_strategy=active_strategy,
            )

        doc_meta_map = self._load_doc_metadata_map(assessment.passing_chunks)
        messages = build_rag_messages(
            question=cleaned_question,
            chunks=assessment.passing_chunks,
            chat_history=chat_history,
            max_history_turns=self.config.max_history_turns,
            doc_metadata_map=doc_meta_map,
        )

        try:
            llm_result = self.llm_engine.generate(
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                num_predict=num_predict,
                num_ctx=num_ctx,
                model=active_model,
            )
        except LLMConnectionError as err:
            logger.warning("Ollama unavailable during generation: %s", err)
            return GeneratedAnswer(
                question=cleaned_question,
                effective_query=effective_query,
                answer=(
                    f"Retrieved {len(assessment.passing_chunks)} relevant passage(s), "
                    f"but local LLM generation failed because Ollama is unreachable.\n\n"
                    f"**Error:** {err}"
                ),
                citations=self._build_fallback_citations(assessment.passing_chunks, doc_meta_map),
                retrieved_chunks=retrieval_response.results,
                retrieval_response=retrieval_response,
                evidence_assessment=assessment,
                insufficient_evidence=False,
                llm_called=True,
                ollama_available=False,
                retrieval_latency_ms=retrieval_response.latency_ms,
                generation_latency_ms=0.0,
                model_name=active_model,
                retrieval_strategy=active_strategy,
                error_message=str(err),
            )
        except LLMError as err:
            logger.warning("LLM generation error: %s", err)
            return GeneratedAnswer(
                question=cleaned_question,
                effective_query=effective_query,
                answer=(
                    f"Retrieved {len(assessment.passing_chunks)} relevant passage(s), "
                    f"but local LLM generation encountered an error.\n\n"
                    f"**Error:** {err}"
                ),
                citations=self._build_fallback_citations(assessment.passing_chunks, doc_meta_map),
                retrieved_chunks=retrieval_response.results,
                retrieval_response=retrieval_response,
                evidence_assessment=assessment,
                insufficient_evidence=False,
                llm_called=True,
                ollama_available=True,
                retrieval_latency_ms=retrieval_response.latency_ms,
                generation_latency_ms=0.0,
                model_name=active_model,
                retrieval_strategy=active_strategy,
                error_message=str(err),
            )

        original_answer = llm_result.text
        final_answer = llm_result.text
        total_gen_latency = llm_result.latency_ms
        lowered_answer = final_answer.lower()
        llm_refused = any(phrase in lowered_answer for phrase in _REFUSAL_PHRASES)

        reliability_report: ReliabilityReport | None = None
        correction_attempted = False
        correction_applied = False
        abstained = False
        verification_latency_ms = 0.0

        if self.config.enable_reliability_checks:
            reliability_report = self.grounding_checker.verify(
                answer_text=final_answer,
                retrieved_chunks=assessment.passing_chunks,
                evidence_assessment=assessment,
                doc_metadata_map=doc_meta_map,
                query=effective_query,
            )

            if not llm_refused:
                needs_correction = (
                    reliability_report.answer_faithfulness in ("Unsupported", "Contradictory")
                    or len(reliability_report.citation_validity.invalid_citations) > 0
                    or reliability_report.claim_support.unsupported > 0
                )
                if self.config.enable_self_correction and needs_correction:
                    correction_attempted = True
                    corrected_text, extra_latency = self._attempt_single_correction(
                        question=cleaned_question,
                        draft_answer=final_answer,
                        report=reliability_report,
                        chunks=assessment.passing_chunks,
                        doc_meta_map=doc_meta_map,
                        temperature=temperature,
                        top_p=top_p,
                        num_predict=num_predict,
                        num_ctx=num_ctx,
                        model=active_model,
                    )
                    total_gen_latency = round(total_gen_latency + extra_latency, 2)
                    if corrected_text and corrected_text != final_answer:
                        candidate_report = self.grounding_checker.verify(
                            answer_text=corrected_text,
                            retrieved_chunks=assessment.passing_chunks,
                            evidence_assessment=assessment,
                            doc_metadata_map=doc_meta_map,
                            query=effective_query,
                        )
                        if self._is_report_improved(reliability_report, candidate_report):
                            final_answer = corrected_text
                            reliability_report = candidate_report
                            correction_applied = True

                final_answer, abstained = self._apply_safe_handling(
                    answer_text=final_answer,
                    report=reliability_report,
                )
                if abstained:
                    llm_refused = True
            verification_latency_ms = reliability_report.verification_latency_ms

        verified_chunk_ids: set[str] | None = None
        if reliability_report is not None and reliability_report.claim_results:
            verified_chunk_ids = {
                cid
                for cr in reliability_report.claim_results
                for cid in cr.supporting_chunk_ids
            }

        citations, fabricated = self._map_citations(
            answer_text=final_answer,
            passing_chunks=assessment.passing_chunks,
            doc_meta_map=doc_meta_map,
            verified_chunk_ids=verified_chunk_ids,
        )
        if reliability_report is not None:
            for invalid in reliability_report.citation_validity.invalid_citations:
                if invalid.raw_text not in fabricated:
                    fabricated.append(invalid.raw_text)

        return GeneratedAnswer(
            question=cleaned_question,
            effective_query=effective_query,
            answer=final_answer,
            citations=citations,
            retrieved_chunks=retrieval_response.results,
            retrieval_response=retrieval_response,
            evidence_assessment=assessment,
            insufficient_evidence=llm_refused,
            llm_called=True,
            ollama_available=True,
            retrieval_latency_ms=retrieval_response.latency_ms,
            generation_latency_ms=total_gen_latency,
            model_name=llm_result.model,
            retrieval_strategy=active_strategy,
            fabricated_citations_detected=fabricated,
            prompt_tokens=llm_result.prompt_tokens,
            completion_tokens=llm_result.completion_tokens,
            reliability_report=reliability_report,
            original_answer=original_answer,
            correction_attempted=correction_attempted,
            correction_applied=correction_applied,
            abstained=abstained,
            verification_latency_ms=verification_latency_ms,
        )

    def _attempt_single_correction(
        self,
        question: str,
        draft_answer: str,
        report: ReliabilityReport,
        chunks: Sequence[RetrievedChunk],
        doc_meta_map: dict[str, dict[str, Any]],
        temperature: float | None,
        top_p: float | None,
        num_predict: int | None,
        num_ctx: int | None,
        model: str,
    ) -> tuple[str | None, float]:
        issues: list[str] = []
        for inv in report.citation_validity.invalid_citations:
            issues.append(f"- Invalid citation {inv.raw_text}: {inv.validation_error}")
        for claim_res in report.claim_results:
            if claim_res.status in ("Unsupported", "Contradictory"):
                issues.append(
                    f"- {claim_res.status} claim '{claim_res.claim.claim_text}': {claim_res.rationale}"
                )
        if report.contradiction_status.has_contradictions:
            issues.append(
                f"- Document contradiction detected: {report.contradiction_status.conflicts[0].description}"
            )

        if not issues:
            return None, 0.0

        base_messages = build_rag_messages(
            question=question,
            chunks=chunks,
            chat_history=None,
            max_history_turns=0,
            doc_metadata_map=doc_meta_map,
        )
        correction_instruction = (
            f"Your previous draft had verification issues:\n{chr(10).join(issues)}\n\n"
            f"PREVIOUS DRAFT:\n{draft_answer}\n\n"
            "Rewrite the answer using ONLY claims strictly verified by <RETRIEVED_CONTEXT> and "
            "ONLY valid [Document Name, p. X] citations from <RETRIEVED_CONTEXT>. "
            "Remove unsupported claims, report any document contradictions openly with both sources, "
            "or state that insufficient evidence exists."
        )
        base_messages.append({"role": "user", "content": correction_instruction})

        try:
            corrected = self.llm_engine.generate(
                messages=base_messages,
                temperature=0.0 if temperature is None else min(temperature, 0.1),
                top_p=top_p,
                num_predict=num_predict,
                num_ctx=num_ctx,
                model=model,
            )
            return corrected.text, corrected.latency_ms
        except LLMError as err:
            logger.warning("Single correction attempt skipped due to LLM error: %s", err)
            return None, 0.0

    @staticmethod
    def _is_report_improved(before: ReliabilityReport, after: ReliabilityReport) -> bool:
        rank = {
            "Supported": 4,
            "Partially supported": 3,
            "Contradictory": 2,
            "Unable to verify": 1,
            "Unsupported": 0,
        }
        before_score = (
            rank.get(before.answer_faithfulness, 0),
            -len(before.citation_validity.invalid_citations),
            -before.claim_support.unsupported,
        )
        after_score = (
            rank.get(after.answer_faithfulness, 0),
            -len(after.citation_validity.invalid_citations),
            -after.claim_support.unsupported,
        )
        return after_score > before_score

    @staticmethod
    def _apply_safe_handling(
        answer_text: str,
        report: ReliabilityReport,
    ) -> tuple[str, bool]:
        should_abstain = report.answer_faithfulness == "Unsupported" or (
            report.answer_faithfulness == "Unable to verify"
            and not report.citation_validity.is_valid
        )
        if should_abstain:
            reasons = [
                f"- {r.claim.claim_id} rejected ({r.rationale})"
                for r in report.claim_results
                if r.status in ("Unsupported", "Contradictory")
            ]
            for inv in report.citation_validity.invalid_citations:
                reasons.append(f"- Invalid citation {inv.raw_text}: {inv.validation_error}")
            reason_block = "\n".join(reasons[:5]) if reasons else "- Claims could not be verified against retrieved evidence."
            abstention = (
                "I cannot provide a verified answer because the generated claims could not be grounded "
                "in the retrieved document passages.\n\n"
                f"**Verification findings:**\n{reason_block}"
            )
            return abstention, True

        notices: list[str] = []
        if report.citation_validity.invalid_citations:
            bad_refs = ", ".join(c.raw_text for c in report.citation_validity.invalid_citations)
            notices.append(f"Unverified citation(s) detected and flagged: {bad_refs}.")

        flagged_claims = [
            r for r in report.claim_results if r.status in ("Unsupported", "Contradictory", "Partially supported")
        ]
        if flagged_claims and report.answer_faithfulness != "Supported":
            summary_items = "; ".join(
                f"{r.claim.claim_id} [{r.status}]: {r.rationale}" for r in flagged_claims[:3]
            )
            notices.append(f"Claim verification notice ({report.answer_faithfulness}): {summary_items}")

        if report.contradiction_status.has_contradictions:
            conflict_lines = "; ".join(
                f"{c.doc_a_name} p.{c.page_a} vs {c.doc_b_name} p.{c.page_b}: {c.description}"
                for c in report.contradiction_status.conflicts[:2]
            )
            notices.append(f"Source contradiction preserved: {conflict_lines}")

        if notices:
            return f"{answer_text}\n\n**Verification Notice:**\n" + "\n".join(f"- {n}" for n in notices), False
        return answer_text, False

    def _load_doc_metadata_map(
        self, chunks: Sequence[RetrievedChunk]
    ) -> dict[str, dict[str, Any]]:
        if self.registry is None:
            return {}
        mapping: dict[str, dict[str, Any]] = {}
        for doc_id in {c.doc_id for c in chunks if c.doc_id}:
            record = self.registry.get_document(doc_id)
            if record is not None:
                mapping[doc_id] = record.metadata
        return mapping

    def _map_citations(
        self,
        answer_text: str,
        passing_chunks: Sequence[RetrievedChunk],
        doc_meta_map: dict[str, dict[str, Any]],
        verified_chunk_ids: set[str] | None = None,
    ) -> tuple[list[CitationItem], list[str]]:
        parsed_refs = extract_citations_from_text(answer_text)
        citations: list[CitationItem] = []
        seen_chunk_ids: set[str] = set()
        fabricated: list[str] = []

        for ref_doc, ref_page in parsed_refs:
            ref_lower = ref_doc.strip().lower()
            page_matches = [
                c
                for c in passing_chunks
                if c.doc_name.strip().lower() == ref_lower and c.page_number == ref_page
            ]
            if not page_matches:
                fabricated.append(f"[{ref_doc}, p. {ref_page}]")
                continue

            preferred = (
                [c for c in page_matches if c.chunk_id in verified_chunk_ids]
                if verified_chunk_ids
                else []
            )
            chosen_chunks = preferred or [page_matches[0]]
            for matched_chunk in chosen_chunks:
                if matched_chunk.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(matched_chunk.chunk_id)
                citations.append(
                    self._chunk_to_citation(
                        matched_chunk,
                        doc_meta_map=doc_meta_map,
                        cited_in_text=True,
                        verified_in_context=True,
                    )
                )

        # Include remaining supporting chunks as unreferenced evidence when useful
        if not citations:
            for chunk in passing_chunks:
                citations.append(
                    self._chunk_to_citation(
                        chunk,
                        doc_meta_map=doc_meta_map,
                        cited_in_text=False,
                        verified_in_context=True,
                    )
                )

        return citations, fabricated

    @staticmethod
    def _find_matching_chunk(
        ref_doc: str,
        ref_page: int,
        chunks: Sequence[RetrievedChunk],
    ) -> RetrievedChunk | None:
        ref_lower = ref_doc.strip().lower()
        for chunk in chunks:
            if chunk.doc_name.strip().lower() == ref_lower and chunk.page_number == ref_page:
                return chunk
        return None

    @staticmethod
    def _build_fallback_citations(
        chunks: Sequence[RetrievedChunk],
        doc_meta_map: dict[str, dict[str, Any]],
    ) -> list[CitationItem]:
        return [
            AnswerGenerator._chunk_to_citation(
                chunk,
                doc_meta_map=doc_meta_map,
                cited_in_text=False,
                verified_in_context=True,
            )
            for chunk in chunks
        ]

    @staticmethod
    def _chunk_to_citation(
        chunk: RetrievedChunk,
        doc_meta_map: dict[str, dict[str, Any]],
        cited_in_text: bool,
        verified_in_context: bool,
    ) -> CitationItem:
        meta = doc_meta_map.get(chunk.doc_id) or chunk.metadata or {}
        page_note = meta.get("page_numbering_note")
        return CitationItem(
            doc_name=chunk.doc_name,
            page_number=chunk.page_number,
            chunk_id=chunk.chunk_id,
            section_heading=chunk.section_heading,
            excerpt=chunk.text,
            source_location=chunk.source_location,
            score=chunk.score,
            cited_in_text=cited_in_text,
            verified_in_context=verified_in_context,
            page_numbering_note=str(page_note) if page_note else None,
        )
