"""JSON and CSV evaluation report generation under data/evaluation/reports/."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.evaluation.evaluator import EvaluationRunResult


def build_report_payload(result: EvaluationRunResult) -> dict[str, Any]:
    """Build complete 12-section evaluation report dictionary."""
    has_generation = result.generation_metrics is not None
    repro = result.reproducibility
    return {
        "report_type": "rag_evaluation_report",
        "run_id": result.run_id,
        "created_at": result.created_at,
        "execution_status": result.execution_status,
        "phase6_generation_evaluated": has_generation,
        "phase_scope": (
            f"Phase 6 RAG Evaluation ({repro.get('num_questions', 0)} curated questions, "
            f"status={result.execution_status})"
        ),
        "top_k": repro.get("top_k"),
        "cases_count": repro.get("num_questions"),
        "summary": {
            "run_id": result.run_id,
            "execution_status": result.execution_status,
            "total_questions": repro.get("num_questions"),
            "failed_or_skipped_count": repro.get("failed_or_skipped_count", 0),
            "interpretation": result.interpretation,
        },
        "strategies": result.retrieval_strategies,
        "retrieval_comparison": result.retrieval_strategies,
        "generation_metrics": result.generation_metrics,
        "citation_validation": result.citation_metrics,
        "reliability_metrics": result.reliability_metrics,
        "faithfulness": (
            {
                "supported_rate": result.generation_metrics.get("faithfulness_supported_rate"),
                "compliant_rate": result.generation_metrics.get("faithfulness_compliant_rate"),
            }
            if result.generation_metrics
            else None
        ),
        "unsupported_claims": (
            {
                "total_claims_extracted": result.reliability_metrics.get("total_claims_extracted"),
                "unsupported_claims": result.reliability_metrics.get("unsupported_claims"),
                "unsupported_claim_rate": result.reliability_metrics.get("unsupported_claim_rate"),
            }
            if result.reliability_metrics
            else None
        ),
        "abstention_performance": result.abstention_metrics,
        "contradiction_detection": result.contradiction_metrics,
        "category_breakdown": result.category_breakdown,
        "cases": result.per_question_results,
        "per_question_results": result.per_question_results,
        "failed_or_skipped_cases": result.failed_or_skipped_cases,
        "reproducibility": repro,
        "limitations": result.limitations,
        "interpretation": result.interpretation,
    }


def save_evaluation_reports(
    result: EvaluationRunResult,
    evaluation_dir: Path,
) -> dict[str, Path]:
    """Persist structured JSON plus retrieval & per-question CSV reports."""
    reports_dir = Path(evaluation_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    payload = build_report_payload(result)
    json_path = reports_dir / f"{result.run_id}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    retrieval_csv_path = reports_dir / f"{result.run_id}_retrieval.csv"
    if result.retrieval_strategies:
        fieldnames = list(result.retrieval_strategies[0].keys())
        with retrieval_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(result.retrieval_strategies)

    cases_csv_path = reports_dir / f"{result.run_id}_cases.csv"
    if result.per_question_results:
        all_keys: list[str] = []
        seen_keys: set[str] = set()
        for row in result.per_question_results:
            for k in row.keys():
                if k not in seen_keys:
                    seen_keys.add(k)
                    all_keys.append(k)
        with cases_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=all_keys)
            writer.writeheader()
            for row in result.per_question_results:
                flat = {
                    k: (json.dumps(v) if isinstance(v, (list, dict)) else v)
                    for k, v in row.items()
                }
                writer.writerow(flat)

    return {
        "json": json_path,
        "retrieval_csv": retrieval_csv_path,
        "cases_csv": cases_csv_path,
    }
