"""Comprehensive tests for Phase 6 RAG evaluation dataset, metrics, evaluator, reports, and UI."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from streamlit.testing.v1 import AppTest

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.evaluation.evaluator import EvaluationConfig, RAGEvaluator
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
from src.evaluation.report_generator import save_evaluation_reports
from src.evaluation.test_dataset import (
    DATASET_VERSION,
    DEFAULT_EVAL_CORPUS_DIR,
    EVALUATION_TEST_CASES,
    EvaluationTestCase,
    GroundTruthValidationError,
    compute_corpus_hash,
    prepare_evaluation_corpus,
    validate_dataset,
)
from src.generation.llm_engine import OllamaLLMEngine
from src.retrieval.models import RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker
from src.services.evaluation_service import execute_evaluation_and_save, list_evaluation_reports
from src.services.ui_state import set_services_override
from tests.test_app import _build_isolated_services


class _EvalFakeEmbedder:
    """Lightweight deterministic embedder clustering key corpus topics for fast unit tests."""

    CLUSTERS = [
        ("minilm", "embedding", "384", "batch", "rrf", "k=60", "qwen2.5", "2048", "chroma", "bm25"),
        ("sec-401", "err-4092", "jwt", "refresh", "mfa", "90 days", "usb", "prohibited"),
        ("leave", "probation", "sick", "parental", "carryover", "handbook", "20", "18"),
        ("401(k)", "wellness", "tuition", "benefits", "1,200", "3,500", "30-day"),
        ("remote", "tuesdays", "thursdays", "10:00", "600", "bitlocker", "encryption"),
        ("revenue", "2,450,000", "18.5%", "410,000", "95,000", "94.2%", "audit", "migration"),
        ("tier-1", "tier-2", "backup", "02:00", "data/uploads", "local", "2 mb"),
    ]

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        rows = []
        for s in sentences:
            lowered = s.lower()
            vec = np.zeros(16, dtype=np.float32)
            for idx, kws in enumerate(self.CLUSTERS):
                for kw in kws:
                    if kw in lowered:
                        vec[idx] += 2.0
            digest = hashlib.sha256(lowered.encode("utf-8")).digest()
            for j in range(len(self.CLUSTERS), 16):
                vec[j] += digest[j] / 800.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return 16


def test_metrics_edge_cases_and_formulas() -> None:
    # Empty retrieval / no relevant chunks / all relevant
    assert precision_at_k([], {"c1"}, k=3) == 0.0
    assert precision_at_k(["c1", "c2"], set(), k=3) == 0.0
    assert precision_at_k(["c1", "c1", "c2"], {"c1", "c2"}, k=2) == 1.0  # Deduplicates
    assert recall_at_k(["c1", "c2"], {"c1", "c2", "c3", "c4"}, k=2) == 0.5
    assert reciprocal_rank_at_k(["x", "y", "c2"], {"c2"}, k=3) == pytest.approx(1 / 3)
    assert hit_rate_at_k(["x", "y"], {"c1"}, k=2) == 0.0

    # Latency stats: median requires n>=2, p95 requires n>=5
    assert compute_latency_stats([]) == {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None}
    assert compute_latency_stats([10.0]) == {"count": 1, "mean_ms": 10.0, "median_ms": None, "p95_ms": None}
    stats5 = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats5["median_ms"] == 30.0
    assert stats5["p95_ms"] == 100.0

    # Context relevance, answer correctness, answer relevance, UCR
    chunks = [
        RetrievedChunk("c1", "d1", "a.txt", 1, 0, None, "", "JWT expires in 15 minutes", "vector", 0.7, cosine_similarity=0.7),
        RetrievedChunk("c2", "d1", "a.txt", 2, 1, None, "", "Unrelated note", "vector", 0.1, cosine_similarity=0.1),
    ]
    assert context_relevance_score("JWT expiration", chunks, similarity_threshold=0.25) == 0.5
    assert answer_correctness_score("Revenue was $2,450,000 (+18.5%).", ["2,450,000", "18.5%"]) == 1.0
    assert answer_correctness_score("Abstained", ["20"], answerable=True, abstained=True) == 0.0
    assert answer_correctness_score("Cannot answer", [], answerable=False, abstained=True) is None
    assert answer_relevance_score("Who is the CEO?", "Insufficient evidence", answerable=False, abstained=True) == 1.0
    assert answer_relevance_score("Who is the CEO?", "John Doe", answerable=False, abstained=False) == 0.0
    assert unsupported_claim_rate(0, 0) is None
    assert unsupported_claim_rate(4, 1) == 0.25

    # Citation, abstention, and contradiction aggregators
    cases = [
        {
            "status": "completed",
            "answerable": True,
            "expects_contradiction": False,
            "abstained_or_refused": False,
            "contradiction_detected": False,
            "valid_citations_count": 2,
            "invalid_citations_count": 1,
            "missing_citations_count": 0,
            "citation_coverage": 1.0,
        },
        {
            "status": "completed",
            "answerable": False,
            "expects_contradiction": False,
            "abstained_or_refused": True,
            "contradiction_detected": False,
            "valid_citations_count": 0,
            "invalid_citations_count": 0,
            "missing_citations_count": 0,
            "citation_coverage": None,
        },
        {
            "status": "completed",
            "answerable": True,
            "expects_contradiction": True,
            "abstained_or_refused": False,
            "contradiction_detected": True,
            "valid_citations_count": 2,
            "invalid_citations_count": 0,
            "missing_citations_count": 0,
            "citation_coverage": 1.0,
        },
    ]
    cite_m = compute_citation_metrics(cases)
    assert cite_m["citation_precision"] == pytest.approx(4 / 5)
    abs_m = compute_abstention_metrics(cases)
    assert abs_m["correct_abstentions"] == 1
    assert abs_m["incorrect_abstentions"] == 0
    con_m = compute_contradiction_metrics(cases)
    assert con_m["contradictions_detected"] == 1
    assert con_m["missed_contradictions"] == 0


def test_dataset_schema_categories_and_missing_ground_truth_detection(tmp_path: Path) -> None:
    counts = validate_dataset(EVALUATION_TEST_CASES)
    assert len(EVALUATION_TEST_CASES) >= 35
    for required_cat in (
        "simple_factual",
        "numerical",
        "date_based",
        "policy",
        "multi_hop",
        "comparison",
        "paraphrased",
        "keyword_mismatch",
        "unanswerable",
        "contradictory",
    ):
        assert counts.get(required_cat, 0) >= 2
    assert counts["contradictory"] >= 3
    assert counts["unanswerable"] >= 3

    corpus_hash = compute_corpus_hash(DEFAULT_EVAL_CORPUS_DIR)
    assert len(corpus_hash) == 64

    # Ground-truth validation catches missing corpus documents
    empty_corpus = tmp_path / "empty_corpus"
    empty_corpus.mkdir()
    with pytest.raises(GroundTruthValidationError, match="empty"):
        compute_corpus_hash(empty_corpus)

    # Duplicate ID rejected
    bad_cases = list(EVALUATION_TEST_CASES) + [EVALUATION_TEST_CASES[0]]
    with pytest.raises(GroundTruthValidationError, match="Duplicate"):
        validate_dataset(bad_cases)

    # Ground-truth chunk mapping works on real corpus
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _EvalFakeEmbedder())
    prepared = prepare_evaluation_corpus(tmp_path / "ws", embedding_engine=engine)
    assert prepared.document_count == 7
    assert prepared.chunk_count >= 7
    for rc in prepared.resolved_cases:
        if rc.case.answerable:
            assert len(rc.relevant_chunk_ids) >= 1
            assert len(rc.relevant_doc_ids) >= 1


def test_evaluator_retrieval_only_missing_ollama_and_unavailable_reranker(tmp_path: Path) -> None:
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _EvalFakeEmbedder())
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError("Ollama offline")
    llm = OllamaLLMEngine(session=session)
    reranker = CrossEncoderReranker(enabled=True, allow_download=False, model_loader=lambda *_: (_ for _ in ()).throw(RuntimeError("No model")))

    evaluator = RAGEvaluator(
        embedding_engine=engine,
        llm_engine=llm,
        reranker=reranker,
    )
    res = evaluator.run(
        eval_workspace=tmp_path / "eval_ws",
        eval_config=EvaluationConfig(
            top_k=3,
            run_retrieval=True,
            run_generation=True,
            enable_reranker=True,
            max_cases=6,
        ),
    )

    assert res.reproducibility["dataset_version"] == DATASET_VERSION
    assert res.reproducibility["reranker_available"] is False
    assert res.execution_status == "partial"
    assert res.generation_metrics is None
    assert len(res.failed_or_skipped_cases) == 6

    rerank_row = next(s for s in res.retrieval_strategies if s["label"] == "Hybrid + Reranking")
    assert rerank_row["status"] == "NOT EXECUTED"
    assert rerank_row["precision_at_k"] is None


def test_evaluator_full_pipeline_mocked_llm_and_report_files(tmp_path: Path) -> None:
    engine = EmbeddingEngine(batch_size=16, model_loader=lambda *_: _EvalFakeEmbedder())

    def fake_post(url: str, json: dict[str, Any], timeout: int) -> MagicMock:
        user_msg = json["messages"][-1]["content"]
        # Respond contextually based on question keywords for realistic mocked evaluation
        lowered = user_msg.lower()
        if "all-minilm" in lowered or "embedding model" in lowered:
            reply = "Dense semantic embeddings use sentence-transformers/all-MiniLM-L6-v2 with 384 dimensions [05_product_rag_architecture.txt, p. 1]."
        elif "sec-401" in lowered:
            reply = "SEC-401 indicates an expired or revoked JWT access token rejected at the API gateway [03_it_security_policy.txt, p. 1]."
        elif "ceo" in lowered or "wi-fi" in lowered or "europe" in lowered:
            reply = "Based on the available documents, there is insufficient evidence to answer this question."
        else:
            reply = "Employees receive 20 paid annual leave days [01_employee_handbook.txt, p. 1], whereas legacy 2025 policy specifies 18 days [02_benefits_policy_2025.txt, p. 1]."
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        resp.json.return_value = {
            "model": "qwen2.5:3b",
            "message": {"role": "assistant", "content": reply},
            "eval_count": 24,
        }
        return resp

    session = MagicMock(spec=requests.Session)
    get_resp = MagicMock(spec=requests.Response)
    get_resp.status_code = 200
    get_resp.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}
    session.get.return_value = get_resp
    session.post.side_effect = fake_post

    llm = OllamaLLMEngine(session=session)
    eval_dir = tmp_path / "evaluation"
    payload = execute_evaluation_and_save(
        evaluation_dir=eval_dir,
        base_config=AppConfig(data_dir=tmp_path / "d", enable_self_correction=False),
        embedding_engine=engine,
        llm_engine=llm,
        top_k=3,
        run_retrieval=True,
        run_generation=True,
        max_cases=5,
    )

    assert payload["execution_status"] == "completed"
    assert payload["generation_metrics"] is not None
    assert payload["reproducibility"]["num_questions"] == 5

    json_path = Path(payload["_filepath"])
    assert json_path.exists()
    assert json_path.parent.name == "reports"
    ret_csv = Path(payload["_csv_paths"]["retrieval"])
    cases_csv = Path(payload["_csv_paths"]["cases"])
    assert ret_csv.exists()
    assert cases_csv.exists()

    with cases_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        assert len(rows) == 5

    loaded_reports = list_evaluation_reports(eval_dir)
    assert len(loaded_reports) == 1


def test_evaluation_dashboard_renders_saved_phase6_report(tmp_path: Path) -> None:
    services = _build_isolated_services(tmp_path)
    # Run retrieval-only evaluation over 6 cases and save under reports/
    execute_evaluation_and_save(
        evaluation_dir=services.config.evaluation_dir,
        base_config=services.config,
        embedding_engine=services.embedding_engine,
        llm_engine=services.llm_engine,
        top_k=3,
        run_retrieval=True,
        run_generation=False,
        max_cases=6,
    )

    ROOT = Path(__file__).resolve().parent.parent
    set_services_override(services)
    try:
        at = AppTest.from_file(str(ROOT / "pages/evaluation.py"))
        at.run(timeout=20)
        assert not at.exception
        assert any("Retrieval Strategy Comparison" in sh.value for sh in at.subheader)
        assert any("Not evaluated" in w.value for w in at.warning)
    finally:
        set_services_override(None)


@pytest.mark.integration
def test_live_ollama_phase6_subset_integration(tmp_path: Path) -> None:
    """Optional live Ollama generation evaluation on a 4-question multi-category subset."""
    cfg = AppConfig(
        data_dir=tmp_path / "d",
        llm_num_ctx=2048,
        llm_max_tokens=160,
        llm_temperature=0.0,
    )
    llm = OllamaLLMEngine(
        base_url=cfg.ollama_base_url,
        model=cfg.ollama_model,
        temperature=0.0,
        num_ctx=2048,
        num_predict=160,
        timeout_seconds=90,
    )
    health = llm.check_health()
    if not (health.available and health.target_model_available):
        pytest.skip(f"Live Ollama Phase 6 integration skipped: {health.message}")

    engine = EmbeddingEngine(model_name=cfg.embedding_model, batch_size=16, device="cpu")
    payload = execute_evaluation_and_save(
        evaluation_dir=tmp_path / "eval_out",
        base_config=cfg,
        embedding_engine=engine,
        llm_engine=llm,
        top_k=3,
        run_retrieval=True,
        run_generation=True,
        max_cases=4,
    )
    assert payload["execution_status"] == "completed"
    assert payload["generation_metrics"] is not None
