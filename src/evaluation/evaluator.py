"""Reproducible end-to-end RAG evaluation pipeline reusing Phases 1-4."""

from __future__ import annotations

import importlib.metadata
import platform
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.evaluation.metrics import (
    answer_correctness_score,
    answer_relevance_score,
    compute_abstention_metrics,
    compute_citation_metrics,
    compute_contradiction_metrics,
    compute_latency_stats,
    context_relevance_score,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    unsupported_claim_rate,
)
from src.evaluation.test_dataset import (
    DATASET_VERSION,
    DEFAULT_EVAL_CORPUS_DIR,
    PreparedEvalCorpus,
    prepare_evaluation_corpus,
)
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_engine import OllamaLLMEngine
from src.reliability.grounding_checker import GroundingChecker
from src.reliability.relevance_checker import RelevanceChecker
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalStrategy
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.helpers import get_process_memory_mb
from src.utils.logging_config import get_logger

logger = get_logger("evaluation.evaluator")


@dataclass(slots=True)
class EvaluationConfig:
    """Configuration for a reproducible retrieval and/or generation evaluation run."""

    top_k: int = 3
    generation_strategy: RetrievalStrategy = "hybrid"
    use_mmr_for_generation: bool = False
    run_retrieval: bool = True
    run_generation: bool = True
    enable_reranker: bool = False
    chunk_size: int = 360
    chunk_overlap: int = 40
    max_cases: int | None = None
    reset_corpus_index: bool = False


@dataclass(slots=True)
class StrategyEvaluationSummary:
    """Retrieval evaluation summary for one strategy; tracks NOT EXECUTED honestly."""

    label: str
    strategy: str
    use_mmr: bool
    status: str  # "executed" | "NOT EXECUTED"
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    mrr: float | None = None
    hit_rate_at_k: float | None = None
    context_relevance: float | None = None
    avg_latency_ms: float | None = None
    median_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    cases_evaluated: int = 0
    reranker_available: bool = False
    not_executed_reason: str | None = None


@dataclass(slots=True)
class EvaluationRunResult:
    """Complete structured evaluation output ready for reporting and dashboard display."""

    run_id: str
    created_at: str
    execution_status: str  # "completed" | "partial" | "retrieval_only"
    reproducibility: dict[str, Any]
    retrieval_strategies: list[dict[str, Any]]
    generation_metrics: dict[str, Any] | None
    citation_metrics: dict[str, Any] | None
    reliability_metrics: dict[str, Any] | None
    abstention_metrics: dict[str, Any] | None
    contradiction_metrics: dict[str, Any] | None
    category_breakdown: list[dict[str, Any]]
    per_question_results: list[dict[str, Any]]
    failed_or_skipped_cases: list[dict[str, Any]]
    limitations: list[str]
    interpretation: str


def _collect_software_versions() -> dict[str, str]:
    packages = (
        "chromadb",
        "sentence-transformers",
        "torch",
        "rank-bm25",
        "pydantic",
        "streamlit",
        "plotly",
    )
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


class RAGEvaluator:
    """Executes reproducible retrieval and end-to-end RAG evaluation runs."""

    def __init__(
        self,
        base_config: AppConfig | None = None,
        embedding_engine: EmbeddingEngine | None = None,
        llm_engine: OllamaLLMEngine | None = None,
        reranker: CrossEncoderReranker | None = None,
        corpus_dir: Path = DEFAULT_EVAL_CORPUS_DIR,
    ) -> None:
        self.base_config = base_config or AppConfig.load_with_overrides()
        self.embedding_engine = embedding_engine or EmbeddingEngine(
            model_name=self.base_config.embedding_model,
            batch_size=self.base_config.embedding_batch_size,
            device=self.base_config.embedding_device,
        )
        self.llm_engine = llm_engine or OllamaLLMEngine(
            base_url=self.base_config.ollama_base_url,
            model=self.base_config.ollama_model,
            temperature=self.base_config.llm_temperature,
            top_p=self.base_config.llm_top_p,
            num_predict=self.base_config.llm_max_tokens,
            num_ctx=self.base_config.llm_num_ctx,
            timeout_seconds=self.base_config.llm_timeout_seconds,
        )
        self.reranker = reranker
        self.corpus_dir = Path(corpus_dir)

    def run(
        self,
        eval_workspace: Path,
        eval_config: EvaluationConfig | None = None,
        progress_callback: Any | None = None,
    ) -> EvaluationRunResult:
        """Execute verified evaluation flow and return structured EvaluationRunResult."""
        cfg = eval_config or EvaluationConfig()
        run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if progress_callback:
            progress_callback(0.05, "Preparing fixed evaluation corpus & validating ground truth...")

        prepared: PreparedEvalCorpus = prepare_evaluation_corpus(
            workspace_dir=eval_workspace,
            embedding_engine=self.embedding_engine,
            corpus_dir=self.corpus_dir,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            reset_workspace=cfg.reset_corpus_index,
        )

        # Separate embedding model warm-up before timed queries
        t_warm = time.perf_counter()
        self.embedding_engine.embed_query("warmup evaluation query")
        embedding_warmup_ms = round((time.perf_counter() - t_warm) * 1000, 2)

        active_reranker = self.reranker or CrossEncoderReranker(
            model_name=self.base_config.reranker_model,
            enabled=cfg.enable_reranker,
            device=self.base_config.embedding_device,
            allow_download=False,
        )

        eval_app_cfg = prepared.pipeline.config.model_copy(
            update={
                "top_k": cfg.top_k,
                "similarity_threshold": self.base_config.similarity_threshold,
                "rrf_k": self.base_config.rrf_k,
                "mmr_lambda": self.base_config.mmr_lambda,
                "reranker_enabled": cfg.enable_reranker,
                "ollama_base_url": self.llm_engine.base_url,
                "ollama_model": self.llm_engine.model,
                "llm_temperature": self.llm_engine.temperature,
                "llm_top_p": self.llm_engine.top_p,
                "llm_max_tokens": self.llm_engine.num_predict,
                "llm_num_ctx": self.llm_engine.num_ctx,
                "llm_timeout_seconds": self.llm_engine.timeout_seconds,
                "enable_reliability_checks": self.base_config.enable_reliability_checks,
                "enable_self_correction": self.base_config.enable_self_correction,
                "use_semantic_grounding": False,
                "use_llm_verifier": False,
            }
        )

        retriever = HybridRetriever(
            chroma_manager=prepared.pipeline.chroma_manager,
            embedding_engine=self.embedding_engine,
            config=eval_app_cfg,
            reranker=active_reranker,
        )
        retriever.refresh_lexical_index()

        selected_cases = (
            prepared.resolved_cases[: cfg.max_cases]
            if cfg.max_cases is not None
            else prepared.resolved_cases
        )

        # 1. Retrieval Evaluation across all 5 configurations
        retrieval_summaries: list[dict[str, Any]] = []
        reranker_available = False
        if cfg.run_retrieval:
            retrieval_summaries, reranker_available = self._evaluate_retrieval_strategies(
                retriever=retriever,
                reranker=active_reranker,
                resolved_cases=selected_cases,
                top_k=cfg.top_k,
                similarity_threshold=eval_app_cfg.similarity_threshold,
                progress_callback=progress_callback,
            )

        # 2. End-to-End Generation & Reliability Evaluation
        per_question_results: list[dict[str, Any]] = []
        failed_or_skipped: list[dict[str, Any]] = []
        llm_warmup_ms: float | None = None
        generation_metrics: dict[str, Any] | None = None
        citation_metrics: dict[str, Any] | None = None
        reliability_metrics: dict[str, Any] | None = None
        abstention_metrics: dict[str, Any] | None = None
        contradiction_metrics: dict[str, Any] | None = None
        execution_status = "retrieval_only"

        if cfg.run_generation:
            if progress_callback:
                progress_callback(0.45, "Checking Ollama availability for generation evaluation...")
            health = self.llm_engine.check_health(timeout=4.0)

            if not (health.available and health.target_model_available):
                execution_status = "partial"
                for item in selected_cases:
                    skip_entry = {
                        "test_id": item.case.test_id,
                        "category": item.case.category,
                        "question": item.case.question,
                        "answerable": item.case.answerable,
                        "expects_contradiction": item.case.expects_contradiction,
                        "status": "skipped",
                        "reason": health.message,
                        "expected_answer": item.case.expected_answer,
                        "generated_answer": None,
                        "ground_truth_chunk_ids": sorted(item.relevant_chunk_ids),
                    }
                    per_question_results.append(skip_entry)
                    failed_or_skipped.append(
                        {"test_id": item.case.test_id, "status": "skipped", "reason": health.message}
                    )
            else:
                # Warm up LLM once before timed generation cases
                t_llm_warm = time.perf_counter()
                try:
                    self.llm_engine.generate(
                        prompt="Reply with OK.",
                        system_prompt="Reply concisely.",
                        temperature=0.0,
                        num_predict=8,
                    )
                    llm_warmup_ms = round((time.perf_counter() - t_llm_warm) * 1000, 2)
                except Exception as warm_err:
                    logger.warning("LLM warmup failed: %s", warm_err)

                answer_generator = AnswerGenerator(
                    config=eval_app_cfg,
                    retriever=retriever,
                    llm_engine=self.llm_engine,
                    relevance_checker=RelevanceChecker(
                        similarity_threshold=eval_app_cfg.similarity_threshold,
                        min_term_coverage=eval_app_cfg.min_term_coverage,
                    ),
                    registry=prepared.pipeline.registry,
                    grounding_checker=GroundingChecker(embedding_engine=self.embedding_engine),
                )

                total_q = len(selected_cases)
                for idx, item in enumerate(selected_cases, start=1):
                    if progress_callback:
                        frac = 0.5 + 0.45 * (idx / max(1, total_q))
                        progress_callback(
                            frac,
                            f"Evaluating {item.case.test_id} ({idx}/{total_q}): {item.case.category}...",
                        )
                    q_outcome = self._evaluate_single_generation_case(
                        item=item,
                        answer_generator=answer_generator,
                        strategy=cfg.generation_strategy,
                        use_mmr=cfg.use_mmr_for_generation,
                        top_k=cfg.top_k,
                    )
                    per_question_results.append(q_outcome)
                    if q_outcome["status"] != "completed":
                        failed_or_skipped.append(
                            {
                                "test_id": item.case.test_id,
                                "status": q_outcome["status"],
                                "reason": q_outcome.get("error_reason", "Unknown error"),
                            }
                        )

                completed_cases = [c for c in per_question_results if c["status"] == "completed"]
                execution_status = (
                    "completed"
                    if len(completed_cases) == len(selected_cases) and len(selected_cases) > 0
                    else "partial"
                )

                if completed_cases:
                    correctness_vals = [
                        float(c["answer_correctness"])
                        for c in completed_cases
                        if c.get("answer_correctness") is not None
                    ]
                    relevance_vals = [
                        float(c["answer_relevance"])
                        for c in completed_cases
                        if c.get("answer_relevance") is not None
                    ]
                    ctx_rel_vals = [
                        float(c["context_relevance"])
                        for c in completed_cases
                        if c.get("context_relevance") is not None
                    ]
                    gen_lat_stats = compute_latency_stats(
                        [
                            float(c["generation_latency_ms"])
                            for c in completed_cases
                            if c.get("llm_called")
                        ]
                    )
                    ret_lat_stats = compute_latency_stats(
                        [float(c["retrieval_latency_ms"]) for c in completed_cases]
                    )

                    total_claims = sum(int(c.get("total_claims", 0)) for c in completed_cases)
                    unsupported_claims = sum(int(c.get("unsupported_claims", 0)) for c in completed_cases)
                    faithful_cases = sum(
                        1
                        for c in completed_cases
                        if c.get("faithfulness_label") in ("Supported", "Unable to verify")
                        and not (not c.get("answerable") and not c.get("abstained_or_refused"))
                    )
                    supported_answerable = [
                        c for c in completed_cases if c.get("answerable")
                    ]
                    supported_rate = (
                        round(
                            sum(1 for c in supported_answerable if c.get("faithfulness_label") == "Supported")
                            / float(len(supported_answerable)),
                            4,
                        )
                        if supported_answerable
                        else None
                    )

                    citation_metrics = compute_citation_metrics(completed_cases)
                    abstention_metrics = compute_abstention_metrics(completed_cases)
                    contradiction_metrics = compute_contradiction_metrics(completed_cases)

                    ucr = unsupported_claim_rate(total_claims, unsupported_claims)
                    generation_metrics = {
                        "answer_correctness": round(mean(correctness_vals), 4) if correctness_vals else None,
                        "faithfulness_supported_rate": supported_rate,
                        "faithfulness_compliant_rate": round(faithful_cases / float(len(completed_cases)), 4),
                        "answer_relevance": round(mean(relevance_vals), 4) if relevance_vals else None,
                        "context_relevance": round(mean(ctx_rel_vals), 4) if ctx_rel_vals else None,
                        "retrieval_latency_stats_ms": ret_lat_stats,
                        "generation_latency_stats_ms": gen_lat_stats,
                    }
                    reliability_metrics = {
                        "total_claims_extracted": total_claims,
                        "unsupported_claims": unsupported_claims,
                        "unsupported_claim_rate": ucr,
                        "citation_validity_rate": citation_metrics["citation_precision"],
                        "avg_citation_coverage": citation_metrics["avg_citation_coverage"],
                        "abstention_rate": abstention_metrics["abstention_rate"],
                        "unanswerable_abstention_accuracy": abstention_metrics["unanswerable_abstention_accuracy"],
                        "contradictions_detected": contradiction_metrics["contradictions_detected"],
                        "contradictions_in_corpus_cases": contradiction_metrics["contradictions_in_corpus_cases"],
                    }

        category_breakdown = self._build_category_breakdown(per_question_results)
        reproducibility = {
            "run_id": run_id,
            "timestamp": created_at,
            "dataset_version": DATASET_VERSION,
            "corpus_hash": prepared.corpus_hash,
            "corpus_documents": prepared.document_count,
            "corpus_chunks": prepared.chunk_count,
            "num_questions": len(selected_cases),
            "embedding_model": self.base_config.embedding_model,
            "llm_model": self.llm_engine.model,
            "retrieval_strategy_for_generation": (
                f"{cfg.generation_strategy}{'+mmr' if cfg.use_mmr_for_generation else ''}"
                if cfg.run_generation
                else "not_executed"
            ),
            "chunking_strategy": "structure_aware",
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "top_k": cfg.top_k,
            "reranker_requested": cfg.enable_reranker,
            "reranker_available": reranker_available,
            "embedding_warmup_ms": embedding_warmup_ms,
            "llm_warmup_ms": llm_warmup_ms,
            "process_memory_mb": get_process_memory_mb(),
            "software_versions": _collect_software_versions(),
            "execution_status": execution_status,
            "failed_or_skipped_count": len(failed_or_skipped),
        }

        limitations = [
            "Answer correctness uses deterministic key-fact recall against curated expected_key_facts rather than human grading.",
            "Answer relevance and context relevance are heuristic signals (term coverage and retrieval similarity), not calibrated probabilities.",
            "Retrieval strategies are benchmarked on 37 curated questions over a fixed 7-document corpus; cross-domain generalization requires larger corpora.",
            "If cross-encoder reranker weights are not cached/enabled, Hybrid + Reranking is marked NOT EXECUTED instead of mislabeling RRF fallback.",
        ]

        interpretation = self._build_interpretation(
            retrieval_summaries=retrieval_summaries,
            generation_metrics=generation_metrics,
            abstention_metrics=abstention_metrics,
            contradiction_metrics=contradiction_metrics,
            execution_status=execution_status,
        )

        if progress_callback:
            progress_callback(1.0, "Evaluation complete.")

        return EvaluationRunResult(
            run_id=run_id,
            created_at=created_at,
            execution_status=execution_status,
            reproducibility=reproducibility,
            retrieval_strategies=retrieval_summaries,
            generation_metrics=generation_metrics,
            citation_metrics=citation_metrics,
            reliability_metrics=reliability_metrics,
            abstention_metrics=abstention_metrics,
            contradiction_metrics=contradiction_metrics,
            category_breakdown=category_breakdown,
            per_question_results=per_question_results,
            failed_or_skipped_cases=failed_or_skipped,
            limitations=limitations,
            interpretation=interpretation,
        )

    def _evaluate_retrieval_strategies(
        self,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        resolved_cases: list[Any],
        top_k: int,
        similarity_threshold: float,
        progress_callback: Any | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        answerable_cases = [item for item in resolved_cases if item.case.answerable]
        configs: list[tuple[str, RetrievalStrategy, bool]] = [
            ("Vector-only", "vector", False),
            ("BM25-only", "bm25", False),
            ("Hybrid (RRF)", "hybrid", False),
            ("Hybrid + MMR", "hybrid", True),
            ("Hybrid + Reranking", "hybrid_rerank", False),
        ]

        reranker_available = bool(reranker.enabled and reranker._ensure_loaded() is not None)
        summaries: list[dict[str, Any]] = []

        for idx, (label, strategy, use_mmr) in enumerate(configs, start=1):
            if progress_callback:
                progress_callback(0.1 + 0.3 * (idx / len(configs)), f"Benchmarking retrieval: {label}...")

            if strategy == "hybrid_rerank" and not reranker_available:
                reason = (
                    "Cross-encoder reranker is disabled in configuration."
                    if not reranker.enabled
                    else (reranker._load_error or "Cross-encoder model unavailable locally.")
                )
                summaries.append(
                    asdict(
                        StrategyEvaluationSummary(
                            label=label,
                            strategy=strategy,
                            use_mmr=use_mmr,
                            status="NOT EXECUTED",
                            cases_evaluated=0,
                            reranker_available=False,
                            not_executed_reason=reason,
                        )
                    )
                )
                continue

            p_vals: list[float] = []
            r_vals: list[float] = []
            mrr_vals: list[float] = []
            hr_vals: list[float] = []
            ctx_rel_vals: list[float] = []
            latencies: list[float] = []

            for item in answerable_cases:
                res = retriever.retrieve(
                    query=item.case.question,
                    top_k=top_k,
                    strategy=strategy,
                    use_mmr=use_mmr,
                )
                retrieved_ids = [c.chunk_id for c in res.results]
                rel_ids = item.relevant_chunk_ids

                p_vals.append(precision_at_k(retrieved_ids, rel_ids, top_k))
                r_vals.append(recall_at_k(retrieved_ids, rel_ids, top_k))
                mrr_vals.append(reciprocal_rank_at_k(retrieved_ids, rel_ids, top_k))
                hr_vals.append(hit_rate_at_k(retrieved_ids, rel_ids, top_k))
                ctx_rel_vals.append(
                    context_relevance_score(
                        item.case.question,
                        res.results,
                        similarity_threshold=similarity_threshold,
                    )
                )
                latencies.append(res.latency_ms)

            lat_stats = compute_latency_stats(latencies)
            summaries.append(
                asdict(
                    StrategyEvaluationSummary(
                        label=label,
                        strategy=strategy,
                        use_mmr=use_mmr,
                        status="executed",
                        precision_at_k=round(mean(p_vals), 4) if p_vals else 0.0,
                        recall_at_k=round(mean(r_vals), 4) if r_vals else 0.0,
                        mrr=round(mean(mrr_vals), 4) if mrr_vals else 0.0,
                        hit_rate_at_k=round(mean(hr_vals), 4) if hr_vals else 0.0,
                        context_relevance=round(mean(ctx_rel_vals), 4) if ctx_rel_vals else 0.0,
                        avg_latency_ms=lat_stats["mean_ms"],  # type: ignore[arg-type]
                        median_latency_ms=lat_stats["median_ms"],  # type: ignore[arg-type]
                        p95_latency_ms=lat_stats["p95_ms"],  # type: ignore[arg-type]
                        cases_evaluated=len(answerable_cases),
                        reranker_available=(strategy == "hybrid_rerank"),
                    )
                )
            )

        return summaries, reranker_available

    @staticmethod
    def _evaluate_single_generation_case(
        item: Any,
        answer_generator: AnswerGenerator,
        strategy: RetrievalStrategy,
        use_mmr: bool,
        top_k: int,
    ) -> dict[str, Any]:
        case = item.case
        try:
            gen = answer_generator.generate_answer(
                question=case.question,
                strategy=strategy,
                use_mmr=use_mmr,
                top_k=top_k,
            )
        except Exception as err:
            return {
                "test_id": case.test_id,
                "category": case.category,
                "question": case.question,
                "answerable": case.answerable,
                "expects_contradiction": case.expects_contradiction,
                "status": "failed",
                "error_reason": f"{type(err).__name__}: {err}",
                "expected_answer": case.expected_answer,
                "generated_answer": None,
                "ground_truth_chunk_ids": sorted(item.relevant_chunk_ids),
            }

        if gen.error_message:
            return {
                "test_id": case.test_id,
                "category": case.category,
                "question": case.question,
                "answerable": case.answerable,
                "expects_contradiction": case.expects_contradiction,
                "status": "failed",
                "error_reason": gen.error_message,
                "expected_answer": case.expected_answer,
                "generated_answer": gen.answer,
                "retrieved_chunk_ids": [c.chunk_id for c in gen.retrieved_chunks],
                "ground_truth_chunk_ids": sorted(item.relevant_chunk_ids),
                "retrieval_latency_ms": gen.retrieval_latency_ms,
                "generation_latency_ms": gen.generation_latency_ms,
                "llm_called": gen.llm_called,
            }

        retrieved_ids = [c.chunk_id for c in gen.retrieved_chunks]
        abstained_or_refused = bool(gen.abstained or gen.insufficient_evidence)
        report = gen.reliability_report

        correctness = answer_correctness_score(
            answer=gen.answer,
            expected_key_facts=case.expected_key_facts,
            answerable=case.answerable,
            abstained=abstained_or_refused,
        )
        ans_rel = answer_relevance_score(
            question=case.question,
            answer=gen.answer,
            answerable=case.answerable,
            abstained=abstained_or_refused,
        )
        ctx_rel = context_relevance_score(
            case.question,
            gen.retrieved_chunks,
            similarity_threshold=answer_generator.relevance_checker.similarity_threshold,
        )

        # Evaluate retrieval recall on this question when answerable
        ret_recall = (
            recall_at_k(retrieved_ids, item.relevant_chunk_ids, top_k)
            if case.answerable and item.relevant_chunk_ids
            else None
        )
        ret_mrr = (
            reciprocal_rank_at_k(retrieved_ids, item.relevant_chunk_ids, top_k)
            if case.answerable and item.relevant_chunk_ids
            else None
        )

        valid_cites = len(report.citation_validity.valid_citations) if report else 0
        invalid_cites = len(report.citation_validity.invalid_citations) if report else len(gen.fabricated_citations_detected)
        missing_cites = len(report.citation_validity.missing_citations) if report else 0
        cite_cov = report.citation_validity.citation_coverage if report else None

        total_claims = report.claim_support.total_claims if report else 0
        unsupported_claims = report.claim_support.unsupported if report else 0
        contradiction_detected = bool(
            report and report.contradiction_status.has_contradictions
        )

        return {
            "test_id": case.test_id,
            "category": case.category,
            "question": case.question,
            "answerable": case.answerable,
            "expects_contradiction": case.expects_contradiction,
            "expected_abstention": case.expected_abstention,
            "status": "completed",
            "expected_answer": case.expected_answer,
            "expected_key_facts": list(case.expected_key_facts),
            "generated_answer": gen.answer,
            "retrieved_chunk_ids": retrieved_ids,
            "retrieved_doc_names": [c.doc_name for c in gen.retrieved_chunks],
            "ground_truth_chunk_ids": sorted(item.relevant_chunk_ids),
            "citations": [
                f"[{c.doc_name}, p. {c.page_number}] ({c.chunk_id})"
                for c in gen.citations
            ],
            "retrieval_recall_at_k": ret_recall,
            "retrieval_mrr": ret_mrr,
            "context_relevance": ctx_rel,
            "answer_correctness": correctness,
            "answer_relevance": ans_rel,
            "evidence_strength": gen.evidence_assessment.evidence_strength,
            "faithfulness_label": report.answer_faithfulness if report else "Not verified",
            "valid_citations_count": valid_cites,
            "invalid_citations_count": invalid_cites,
            "missing_citations_count": missing_cites,
            "citation_coverage": cite_cov,
            "total_claims": total_claims,
            "unsupported_claims": unsupported_claims,
            "contradiction_detected": contradiction_detected,
            "abstained_or_refused": abstained_or_refused,
            "correction_attempted": gen.correction_attempted,
            "correction_applied": gen.correction_applied,
            "llm_called": gen.llm_called,
            "retrieval_latency_ms": gen.retrieval_latency_ms,
            "generation_latency_ms": gen.generation_latency_ms,
            "verification_latency_ms": gen.verification_latency_ms,
        }

    @staticmethod
    def _build_category_breakdown(per_question: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for row in per_question:
            by_cat.setdefault(str(row.get("category", "unknown")), []).append(row)

        breakdown: list[dict[str, Any]] = []
        for cat, items in by_cat.items():
            completed = [x for x in items if x.get("status") == "completed"]
            corr = [float(x["answer_correctness"]) for x in completed if x.get("answer_correctness") is not None]
            rel = [float(x["answer_relevance"]) for x in completed if x.get("answer_relevance") is not None]
            rec = [float(x["retrieval_recall_at_k"]) for x in completed if x.get("retrieval_recall_at_k") is not None]
            breakdown.append(
                {
                    "category": cat,
                    "total_cases": len(items),
                    "completed_cases": len(completed),
                    "avg_retrieval_recall": round(mean(rec), 4) if rec else None,
                    "avg_answer_correctness": round(mean(corr), 4) if corr else None,
                    "avg_answer_relevance": round(mean(rel), 4) if rel else None,
                    "abstentions": sum(1 for x in completed if x.get("abstained_or_refused")),
                }
            )
        return breakdown

    @staticmethod
    def _build_interpretation(
        retrieval_summaries: list[dict[str, Any]],
        generation_metrics: dict[str, Any] | None,
        abstention_metrics: dict[str, Any] | None,
        contradiction_metrics: dict[str, Any] | None,
        execution_status: str,
    ) -> str:
        parts: list[str] = []
        executed = [s for s in retrieval_summaries if s.get("status") == "executed"]
        if executed:
            best_mrr = max(executed, key=lambda s: float(s.get("mrr") or 0.0))
            fastest = min(executed, key=lambda s: float(s.get("avg_latency_ms") or float("inf")))
            parts.append(
                f"Across {best_mrr['cases_evaluated']} answerable benchmark queries, "
                f"{best_mrr['label']} achieved the highest MRR ({best_mrr['mrr']:.4f}, "
                f"Recall@K={best_mrr['recall_at_k']:.4f}), while {fastest['label']} was fastest "
                f"at {fastest['avg_latency_ms']} ms mean latency."
            )

        not_exec = [s for s in retrieval_summaries if s.get("status") != "executed"]
        if not_exec:
            parts.append(
                f"{', '.join(s['label'] for s in not_exec)} was NOT EXECUTED "
                f"({not_exec[0].get('not_executed_reason', 'unavailable')})."
            )

        if generation_metrics:
            parts.append(
                f"End-to-end generation ({execution_status}) recorded key-fact correctness="
                f"{generation_metrics.get('answer_correctness')}, "
                f"answer relevance={generation_metrics.get('answer_relevance')}, "
                f"and supported faithfulness rate={generation_metrics.get('faithfulness_supported_rate')}."
            )
        if abstention_metrics and abstention_metrics.get("unanswerable_total"):
            parts.append(
                f"Unanswerable abstention accuracy: {abstention_metrics['correct_abstentions']}/"
                f"{abstention_metrics['unanswerable_total']} (incorrect abstentions on answerable "
                f"queries: {abstention_metrics['incorrect_abstentions']})."
            )
        if contradiction_metrics and contradiction_metrics.get("contradictions_in_corpus_cases"):
            parts.append(
                f"Contradiction detection flagged {contradiction_metrics['contradictions_detected']}/"
                f"{contradiction_metrics['contradictions_in_corpus_cases']} expected conflict cases."
            )
        return " ".join(parts) if parts else "Evaluation completed with no executed metrics."
