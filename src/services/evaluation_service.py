"""Evaluation execution and persisted report loading service for the Evaluation Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.evaluation.evaluator import EvaluationConfig, RAGEvaluator
from src.evaluation.report_generator import build_report_payload, save_evaluation_reports
from src.generation.llm_engine import OllamaLLMEngine
from src.retrieval.hybrid_retriever import RetrievalStrategy
from src.retrieval.reranker import CrossEncoderReranker


def list_evaluation_reports(evaluation_dir: Path) -> list[dict[str, Any]]:
    """Load saved evaluation JSON reports from reports/ and evaluation root newest-first."""
    eval_dir = Path(evaluation_dir)
    if not eval_dir.exists():
        return []

    candidate_paths: list[Path] = []
    reports_dir = eval_dir / "reports"
    if reports_dir.exists():
        candidate_paths.extend(reports_dir.glob("*.json"))
    candidate_paths.extend(eval_dir.glob("*.json"))

    reports: list[dict[str, Any]] = []
    for path in sorted(candidate_paths, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload["_filename"] = path.name
                payload["_filepath"] = str(path)
                reports.append(payload)
        except Exception:
            continue
    return reports


def execute_evaluation_and_save(
    evaluation_dir: Path,
    base_config: AppConfig,
    embedding_engine: EmbeddingEngine | None = None,
    llm_engine: OllamaLLMEngine | None = None,
    top_k: int = 3,
    generation_strategy: RetrievalStrategy = "hybrid",
    use_mmr_for_generation: bool = False,
    run_retrieval: bool = True,
    run_generation: bool = True,
    enable_reranker: bool = False,
    max_cases: int | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Run Phase 6 evaluation pipeline, save JSON/CSV reports, and return dashboard payload."""
    eval_dir = Path(evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_workspace = eval_dir / ".eval_corpus_workspace"

    reranker = CrossEncoderReranker(
        model_name=base_config.reranker_model,
        enabled=enable_reranker,
        device=base_config.embedding_device,
        allow_download=False,
    )
    evaluator = RAGEvaluator(
        base_config=base_config,
        embedding_engine=embedding_engine,
        llm_engine=llm_engine,
        reranker=reranker,
    )
    result = evaluator.run(
        eval_workspace=eval_workspace,
        eval_config=EvaluationConfig(
            top_k=top_k,
            generation_strategy=generation_strategy,
            use_mmr_for_generation=use_mmr_for_generation,
            run_retrieval=run_retrieval,
            run_generation=run_generation,
            enable_reranker=enable_reranker,
            max_cases=max_cases,
        ),
        progress_callback=progress_callback,
    )
    saved_paths = save_evaluation_reports(result, eval_dir)
    payload = build_report_payload(result)
    payload["_filename"] = saved_paths["json"].name
    payload["_filepath"] = str(saved_paths["json"])
    payload["_csv_paths"] = {
        "retrieval": str(saved_paths["retrieval_csv"]),
        "cases": str(saved_paths["cases_csv"]),
    }
    return payload
