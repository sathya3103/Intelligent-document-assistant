"""Reproducible retrieval benchmark comparing Vector, BM25, Hybrid, MMR, and Reranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from config import AppConfig
from src.embeddings.embedding_engine import EmbeddingEngine
from src.evaluation.metrics import (
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalStrategy
from src.retrieval.reranker import CrossEncoderReranker


@dataclass(slots=True)
class RetrievalBenchmarkCase:
    """Single retrieval benchmark query with ground-truth relevant phrase and doc."""

    case_id: str
    query: str
    relevant_doc_name: str
    expected_phrase: str


@dataclass(slots=True)
class StrategyBenchmarkResult:
    """Aggregated retrieval metrics for a single retrieval configuration."""

    label: str
    precision_at_k: float
    recall_at_k: float
    mrr: float
    hit_rate_at_k: float
    avg_latency_ms: float
    cases_evaluated: int
    reranker_active_cases: int = 0


SAMPLE_DOCUMENTS: dict[str, str] = {
    "rag_architecture.txt": (
        "# 1. Hybrid Retrieval Design\n\n"
        "Hybrid retrieval fuses dense semantic embeddings from ChromaDB with sparse BM25Okapi "
        "keyword scores using Reciprocal Rank Fusion (RRF) with smoothing constant k=60.\n\n"
        "# 2. Hardware Budget\n\n"
        "The local deployment targets a Windows 11 laptop with 8 GB RAM and CPU-only execution, "
        "encoding text in small batches of 16 chunks using all-MiniLM-L6-v2."
    ),
    "security_policy.txt": (
        "# Access Control and Tokens\n\n"
        "API authentication uses short-lived JWT access tokens expiring in 15 minutes and "
        "rotating refresh tokens stored with SHA-256 hashes.\n\n"
        "# Incident Error Codes\n\n"
        "Error code ERR-4092 indicates a stale vector index lock during concurrent document deletion."
    ),
    "evaluation_guide.txt": (
        "# Retrieval Metrics\n\n"
        "Precision@K measures the fraction of top-K retrieved chunks that are relevant, while "
        "Mean Reciprocal Rank (MRR) rewards placing the first relevant passage near rank 1.\n\n"
        "# Diversity Control\n\n"
        "Maximal Marginal Relevance (MMR) balances query relevance against inter-chunk cosine "
        "redundancy using a configurable lambda parameter."
    ),
    "compliance_handbook.txt": (
        "# Data Retention\n\n"
        "Uploaded documents remain locally on disk in data/uploads and are never transmitted "
        "to external paid LLM endpoints. Audit logs rotate every 2 MB with 3 backups.\n\n"
        "# Citation Standard\n\n"
        "Every factual response must include exact document name and page number citations."
    ),
}


BENCHMARK_CASES: list[RetrievalBenchmarkCase] = [
    RetrievalBenchmarkCase(
        case_id="Q1",
        query="What smoothing constant does Reciprocal Rank Fusion use?",
        relevant_doc_name="rag_architecture.txt",
        expected_phrase="Reciprocal Rank Fusion (RRF) with smoothing constant k=60",
    ),
    RetrievalBenchmarkCase(
        case_id="Q2",
        query="What batch size is used for encoding embeddings on 8 GB RAM?",
        relevant_doc_name="rag_architecture.txt",
        expected_phrase="small batches of 16 chunks",
    ),
    RetrievalBenchmarkCase(
        case_id="Q3",
        query="What does error code ERR-4092 mean?",
        relevant_doc_name="security_policy.txt",
        expected_phrase="ERR-4092",
    ),
    RetrievalBenchmarkCase(
        case_id="Q4",
        query="How long do JWT access tokens remain valid?",
        relevant_doc_name="security_policy.txt",
        expected_phrase="15 minutes",
    ),
    RetrievalBenchmarkCase(
        case_id="Q5",
        query="How does MMR prevent redundant chunks in search results?",
        relevant_doc_name="evaluation_guide.txt",
        expected_phrase="inter-chunk cosine redundancy",
    ),
    RetrievalBenchmarkCase(
        case_id="Q6",
        query="Which metric rewards placing the first relevant passage near rank 1?",
        relevant_doc_name="evaluation_guide.txt",
        expected_phrase="Mean Reciprocal Rank (MRR)",
    ),
    RetrievalBenchmarkCase(
        case_id="Q7",
        query="What is the rotation policy for application audit logs?",
        relevant_doc_name="compliance_handbook.txt",
        expected_phrase="rotate every 2 MB with 3 backups",
    ),
    RetrievalBenchmarkCase(
        case_id="Q8",
        query="Where are uploaded documents stored and are paid APIs used?",
        relevant_doc_name="compliance_handbook.txt",
        expected_phrase="data/uploads",
    ),
]


def run_retrieval_comparison(
    workspace_dir: Path,
    embedding_engine: EmbeddingEngine | None = None,
    reranker: CrossEncoderReranker | None = None,
    top_k: int = 3,
) -> tuple[list[StrategyBenchmarkResult], dict[str, set[str]]]:
    """Ingest sample corpus, derive ground-truth chunk IDs, and compare 5 retrieval strategies."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        data_dir=workspace_dir / "data",
        upload_dir=workspace_dir / "data" / "uploads",
        processed_dir=workspace_dir / "data" / "processed",
        evaluation_dir=workspace_dir / "data" / "evaluation",
        vectordb_dir=workspace_dir / "vectordb",
        logs_dir=workspace_dir / "logs",
        registry_db_path=workspace_dir / "data" / "processed" / "registry.db",
        chunking_strategy="structure_aware",
        chunk_size=240,
        chunk_overlap=30,
        embedding_batch_size=16,
    )

    engine = embedding_engine or EmbeddingEngine(
        model_name=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
        device=cfg.embedding_device,
    )
    pipeline = IngestionPipeline(config=cfg, embedding_engine=engine)

    docs_dir = workspace_dir / "corpus"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLE_DOCUMENTS.items():
        file_path = docs_dir / filename
        file_path.write_text(content, encoding="utf-8")
        pipeline.ingest_file(file_path)

    all_chunks = pipeline.chroma_manager.get_all_chunks()
    ground_truth_ids: dict[str, set[str]] = {}
    for case in BENCHMARK_CASES:
        matching_ids = {
            str(chunk["chunk_id"])
            for chunk in all_chunks
            if (chunk.get("metadata") or {}).get("doc_name") == case.relevant_doc_name
            and case.expected_phrase.lower() in str(chunk.get("text", "")).lower()
        }
        if not matching_ids:
            raise RuntimeError(
                f"Benchmark case '{case.case_id}' matched 0 chunks in '{case.relevant_doc_name}'."
            )
        ground_truth_ids[case.case_id] = matching_ids

    active_reranker = reranker or CrossEncoderReranker(
        model_name=cfg.reranker_model,
        enabled=False,
        allow_download=False,
    )
    retriever = HybridRetriever(
        chroma_manager=pipeline.chroma_manager,
        embedding_engine=engine,
        config=cfg,
        reranker=active_reranker,
    )
    retriever.refresh_lexical_index()

    configs: list[tuple[str, RetrievalStrategy, bool]] = [
        ("Vector-only", "vector", False),
        ("BM25-only", "bm25", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + MMR", "hybrid", True),
        ("Hybrid + Reranking", "hybrid_rerank", False),
    ]

    summaries: list[StrategyBenchmarkResult] = []
    for label, strategy, use_mmr in configs:
        p_scores: list[float] = []
        r_scores: list[float] = []
        mrr_scores: list[float] = []
        hr_scores: list[float] = []
        latencies: list[float] = []
        rerank_active = 0

        for case in BENCHMARK_CASES:
            response = retriever.retrieve(
                query=case.query,
                top_k=top_k,
                strategy=strategy,
                use_mmr=use_mmr,
            )
            retrieved_ids = [c.chunk_id for c in response.results]
            rel_ids = ground_truth_ids[case.case_id]

            p_scores.append(precision_at_k(retrieved_ids, rel_ids, top_k))
            r_scores.append(recall_at_k(retrieved_ids, rel_ids, top_k))
            mrr_scores.append(reciprocal_rank_at_k(retrieved_ids, rel_ids, top_k))
            hr_scores.append(hit_rate_at_k(retrieved_ids, rel_ids, top_k))
            latencies.append(response.latency_ms)
            if response.reranker_used:
                rerank_active += 1

        summaries.append(
            StrategyBenchmarkResult(
                label=label,
                precision_at_k=round(mean(p_scores), 4),
                recall_at_k=round(mean(r_scores), 4),
                mrr=round(mean(mrr_scores), 4),
                hit_rate_at_k=round(mean(hr_scores), 4),
                avg_latency_ms=round(mean(latencies), 2),
                cases_evaluated=len(BENCHMARK_CASES),
                reranker_active_cases=rerank_active,
            )
        )

    return summaries, ground_truth_ids
