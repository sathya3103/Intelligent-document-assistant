"""Real-data aggregation service for the Dashboard page."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any

from src.services.app_service import BackendServices
from src.utils.helpers import get_process_memory_mb


def get_dashboard_snapshot(
    services: BackendServices,
    check_ollama: bool = True,
) -> dict[str, Any]:
    """Collect real document, chunk, query, latency, and health metrics without fabrication."""
    docs = services.registry.list_documents()
    reg_stats = services.registry.get_stats()
    chroma_chunks = services.chroma_manager.count_chunks()

    total_docs = len(docs)
    indexed_docs = reg_stats["indexed_docs"]
    failed_docs = reg_stats["failed_docs"]

    type_counts = Counter(doc.file_type.upper() for doc in docs)
    status_counts = Counter(doc.status.capitalize() for doc in docs)

    queries = services.chat_store.get_query_metrics()
    total_queries = len(queries)

    ret_latencies = [float(q["retrieval_latency_ms"]) for q in queries if q.get("retrieval_latency_ms") is not None]
    gen_latencies = [
        float(q["generation_latency_ms"])
        for q in queries
        if q.get("llm_called") and q.get("generation_latency_ms") is not None
    ]
    ver_latencies = [
        float(q["verification_latency_ms"])
        for q in queries
        if q.get("verification_latency_ms") is not None and float(q["verification_latency_ms"]) > 0
    ]

    strategy_counts = Counter(str(q.get("strategy", "unknown")) for q in queries)
    faithfulness_counts = Counter(str(q.get("answer_faithfulness", "Unknown")) for q in queries)

    ollama_health = (
        services.llm_engine.check_health(timeout=2.5)
        if check_ollama
        else None
    )

    return {
        "total_documents": total_docs,
        "indexed_documents": indexed_docs,
        "failed_documents": failed_docs,
        "total_chunks": chroma_chunks,
        "total_questions": total_queries,
        "avg_retrieval_latency_ms": round(mean(ret_latencies), 2) if ret_latencies else None,
        "avg_generation_latency_ms": round(mean(gen_latencies), 2) if gen_latencies else None,
        "avg_verification_latency_ms": round(mean(ver_latencies), 2) if ver_latencies else None,
        "doc_type_counts": dict(type_counts),
        "doc_status_counts": dict(status_counts),
        "strategy_counts": dict(strategy_counts),
        "faithfulness_counts": dict(faithfulness_counts),
        "recent_documents": docs[:8],
        "recent_queries": list(reversed(queries[-10:])),
        "all_queries": queries,
        "ollama_health": ollama_health,
        "embedding_loaded": services.embedding_engine.is_loaded,
        "embedding_model": services.config.embedding_model,
        "reranker_enabled": services.config.reranker_enabled,
        "reranker_loaded": services.hybrid_retriever.reranker.is_loaded,
        "chroma_collection": services.config.chroma_collection_name,
        "process_memory_mb": get_process_memory_mb(),
    }
