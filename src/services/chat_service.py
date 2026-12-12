"""Persistent storage for conversational chat history and real query telemetry."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.answer_generator import GeneratedAnswer


class ChatHistoryStore:
    """Persists chat turns and query latency/reliability metrics to JSON files."""

    def __init__(self, processed_dir: Path) -> None:
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.chat_file = self.processed_dir / "chat_history.json"
        self.metrics_file = self.processed_dir / "query_metrics.json"

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_state(self) -> dict[str, Any]:
        """Return persisted active conversation ID and message list."""
        data = self._read_json(
            self.chat_file,
            {"conversation_id": uuid.uuid4().hex[:10], "messages": []},
        )
        if not isinstance(data, dict):
            return {"conversation_id": uuid.uuid4().hex[:10], "messages": []}
        data.setdefault("conversation_id", uuid.uuid4().hex[:10])
        data.setdefault("messages", [])
        return data

    def save_messages(self, conversation_id: str, messages: list[dict[str, Any]]) -> None:
        """Persist current conversation messages to disk."""
        self._write_json(
            self.chat_file,
            {
                "conversation_id": conversation_id,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "messages": messages,
            },
        )

    def clear_conversation(self) -> dict[str, Any]:
        """Clear messages for the active conversation or start a fresh one."""
        fresh = {"conversation_id": uuid.uuid4().hex[:10], "messages": []}
        self._write_json(self.chat_file, fresh)
        return fresh

    def record_query_result(self, result: GeneratedAnswer) -> dict[str, Any]:
        """Append real retrieval, generation, and reliability telemetry for Dashboard."""
        metrics = self.get_query_metrics()
        report = result.reliability_report
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": result.question,
            "strategy": result.retrieval_strategy,
            "model_name": result.model_name,
            "retrieval_latency_ms": float(result.retrieval_latency_ms),
            "generation_latency_ms": float(result.generation_latency_ms),
            "verification_latency_ms": float(result.verification_latency_ms),
            "evidence_strength": result.evidence_assessment.evidence_strength,
            "answer_faithfulness": report.answer_faithfulness if report else "Not verified",
            "citation_valid": report.citation_validity.is_valid if report else None,
            "citation_coverage": report.citation_validity.citation_coverage if report else None,
            "has_contradictions": report.contradiction_status.has_contradictions if report else False,
            "insufficient_evidence": bool(result.insufficient_evidence),
            "abstained": bool(result.abstained),
            "ollama_available": bool(result.ollama_available),
            "llm_called": bool(result.llm_called),
            "error_message": result.error_message,
        }
        metrics.append(entry)
        # Keep recent 500 query metrics bounded on disk
        self._write_json(self.metrics_file, metrics[-500:])
        return entry

    def get_query_metrics(self) -> list[dict[str, Any]]:
        """Return all recorded real query telemetry entries."""
        raw = self._read_json(self.metrics_file, [])
        return raw if isinstance(raw, list) else []

    @staticmethod
    def serialize_generated_answer(result: GeneratedAnswer) -> dict[str, Any]:
        """Convert GeneratedAnswer into a JSON-serializable dict for chat persistence."""
        report = result.reliability_report
        citations_data = [
            {
                "doc_name": c.doc_name,
                "page_number": c.page_number,
                "chunk_id": c.chunk_id,
                "section_heading": c.section_heading,
                "excerpt": c.excerpt,
                "source_location": c.source_location,
                "score": c.score,
                "cited_in_text": c.cited_in_text,
                "verified_in_context": c.verified_in_context,
                "page_numbering_note": c.page_numbering_note,
            }
            for c in result.citations
        ]

        reliability_data: dict[str, Any] | None = None
        if report is not None:
            reliability_data = {
                "retrieval_evidence_strength": report.retrieval_evidence_strength,
                "answer_faithfulness": report.answer_faithfulness,
                "citation_valid": report.citation_validity.is_valid,
                "citation_coverage": report.citation_validity.citation_coverage,
                "valid_citations_count": len(report.citation_validity.valid_citations),
                "invalid_citations": [c.raw_text for c in report.citation_validity.invalid_citations],
                "missing_citations_count": len(report.citation_validity.missing_citations),
                "claim_support": {
                    "total_claims": report.claim_support.total_claims,
                    "supported": report.claim_support.supported,
                    "partially_supported": report.claim_support.partially_supported,
                    "unsupported": report.claim_support.unsupported,
                    "contradictory": report.claim_support.contradictory,
                    "unable_to_verify": report.claim_support.unable_to_verify,
                },
                "has_contradictions": report.contradiction_status.has_contradictions,
                "contradiction_summary": report.contradiction_status.summary,
                "conflicts": [
                    {
                        "doc_a_name": cf.doc_a_name,
                        "page_a": cf.page_a,
                        "passage_a": cf.passage_a,
                        "doc_b_name": cf.doc_b_name,
                        "page_b": cf.page_b,
                        "passage_b": cf.passage_b,
                        "description": cf.description,
                    }
                    for cf in report.contradiction_status.conflicts
                ],
                "verification_latency_ms": report.verification_latency_ms,
                "score_methodology_note": report.score_methodology_note,
            }

        return {
            "role": "assistant",
            "content": result.answer,
            "question": result.question,
            "effective_query": result.effective_query,
            "retrieval_strategy": result.retrieval_strategy,
            "model_name": result.model_name,
            "insufficient_evidence": result.insufficient_evidence,
            "abstained": result.abstained,
            "llm_called": result.llm_called,
            "ollama_available": result.ollama_available,
            "error_message": result.error_message,
            "correction_attempted": result.correction_attempted,
            "correction_applied": result.correction_applied,
            "retrieval_latency_ms": result.retrieval_latency_ms,
            "generation_latency_ms": result.generation_latency_ms,
            "verification_latency_ms": result.verification_latency_ms,
            "evidence_strength": result.evidence_assessment.evidence_strength,
            "evidence_reason": result.evidence_assessment.reason,
            "citations": citations_data,
            "fabricated_citations_detected": list(result.fabricated_citations_detected),
            "reliability": reliability_data,
        }
