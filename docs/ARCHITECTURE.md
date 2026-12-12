# System Architecture — Intelligent Document Assistant

## 1. Architectural Principles

The application separates **Document Ingestion** from **Question Answering & Reliability Verification**, connected through persistent storage (ChromaDB + SQLite + JSON telemetry) and orchestrated in the UI via lazy-loaded `@st.cache_resource` singletons.

- **Local-First & Zero Paid APIs**: Embeddings run locally via `sentence-transformers/all-MiniLM-L6-v2` on CPU; generation runs locally via Ollama (`qwen2.5:3b`).
- **8 GB RAM Optimization**: Lazy model initialization, small embedding batch size (`16`), `local_files_only=True` fast-path cache loading, disabled-by-default optional cross-encoder reranker, and conservative `num_ctx=2048`.

---

## 2. High-Level Pipeline Diagram

```mermaid
flowchart TB
    subgraph Ingestion["A. Document Ingestion Pipeline"]
        U[Upload PDF / DOCX / TXT] --> V[DocumentLoader: Validation & Extraction]
        V --> C[TextCleaner & Header/Footer Removal]
        C --> M[MetadataExtractor: Headings & Page Info]
        M --> K[DocumentChunker: Fixed / Recursive / Structure-Aware]
        K --> E[EmbeddingEngine: all-MiniLM-L6-v2 CPU Batch=16]
        E --> DB[(ChromaDB PersistentClient + SQLite DocumentRegistry)]
    end

    subgraph QA["B. Question Answering & Reliability Pipeline"]
        Q[User Query + Recent History] --> FQ[Follow-up Contextualization]
        FQ --> RET[HybridRetriever: Vector / BM25 / RRF / MMR / Optional Rerank]
        DB --> RET
        RET --> GATE{RelevanceChecker Sufficiency Gate}
        GATE -- Insufficient --> REF[Structured Refusal without LLM]
        GATE -- Sufficient --> PROMPT[Strict Grounded Prompt + Untrusted Context Isolation]
        PROMPT --> LLM[OllamaLLMEngine: qwen2.5:3b /api/chat]
        LLM --> REL[GroundingChecker + CitationValidator + ClaimExtractor + ContradictionDetector]
        REL -- Needs Correction max 1 retry --> LLM
        REL -- Verified / Safe Handling --> OUT[Final Answer + Citations + Reliability Badges]
    end
```

---

## 3. Module Responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Config | [config.py](file:///c:/dev/RAG_TNS/config.py) | Pydantic-validated settings, environment loading, runtime JSON overrides (`settings.json`). |
| Ingestion | [document_loader.py](file:///c:/dev/RAG_TNS/src/ingestion/document_loader.py) | File extension/size/integrity checks, PyMuPDF (`pypdf` fallback), `python-docx` (logical page-break note), TXT multi-encoding extraction. |
| Ingestion | [text_cleaner.py](file:///c:/dev/RAG_TNS/src/ingestion/text_cleaner.py) | Unicode NFC normalization, control/zero-width removal, hyphen repair, repeated PDF header/footer stripping. |
| Ingestion | [chunker.py](file:///c:/dev/RAG_TNS/src/ingestion/chunker.py) | `fixed`, `recursive`, and `structure_aware` chunking preserving `doc_id`, `doc_name`, `page_number`, `chunk_index`, `section_heading`, `source_location`. |
| Ingestion | [pipeline.py](file:///c:/dev/RAG_TNS/src/ingestion/pipeline.py) | SHA-256 deduplication, atomic ingestion/rollback, safe deletion, in-place re-indexing, SQLite/Chroma consistency check. |
| Embeddings | [embedding_engine.py](file:///c:/dev/RAG_TNS/src/embeddings/embedding_engine.py) | Lazy CPU `SentenceTransformer` wrapper (`batch_size=16`, L2 normalized, `local_files_only=True` fast-path). |
| Storage | [chroma_manager.py](file:///c:/dev/RAG_TNS/src/vectorstore/chroma_manager.py), [document_registry.py](file:///c:/dev/RAG_TNS/src/vectorstore/document_registry.py) | Persistent cosine-space ChromaDB CRUD + SQLite document status registry (`indexed` / `failed`). |
| Retrieval | [vector_retriever.py](file:///c:/dev/RAG_TNS/src/retrieval/vector_retriever.py), [bm25_retriever.py](file:///c:/dev/RAG_TNS/src/retrieval/bm25_retriever.py), [fusion.py](file:///c:/dev/RAG_TNS/src/retrieval/fusion.py), [mmr.py](file:///c:/dev/RAG_TNS/src/retrieval/mmr.py), [reranker.py](file:///c:/dev/RAG_TNS/src/retrieval/reranker.py), [hybrid_retriever.py](file:///c:/dev/RAG_TNS/src/retrieval/hybrid_retriever.py) | Dense cosine search, BM25Okapi with tiny-corpus IDF guard, weighted RRF fusion, MMR diversity selection, and optional lazy cross-encoder reranking with graceful fallback. |
| Generation | [llm_engine.py](file:///c:/dev/RAG_TNS/src/generation/llm_engine.py), [prompt_templates.py](file:///c:/dev/RAG_TNS/src/generation/prompt_templates.py), [answer_generator.py](file:///c:/dev/RAG_TNS/src/generation/answer_generator.py) | Direct HTTP Ollama client, prompt-injection-isolated templates, follow-up query resolution, single-retry correction, and safe abstention. |
| Reliability | [relevance_checker.py](file:///c:/dev/RAG_TNS/src/reliability/relevance_checker.py), [citation_validator.py](file:///c:/dev/RAG_TNS/src/reliability/citation_validator.py), [claim_extractor.py](file:///c:/dev/RAG_TNS/src/reliability/claim_extractor.py), [contradiction_detector.py](file:///c:/dev/RAG_TNS/src/reliability/contradiction_detector.py), [grounding_checker.py](file:///c:/dev/RAG_TNS/src/reliability/grounding_checker.py) | Pre-generation sufficiency gate, `[Doc, p. X]` validation, atomic claim extraction, query-relevant & qualifier-aware contradiction detection, and 5-dimension `ReliabilityReport`. |
| Evaluation | [test_dataset.py](file:///c:/dev/RAG_TNS/src/evaluation/test_dataset.py), [metrics.py](file:///c:/dev/RAG_TNS/src/evaluation/metrics.py), [evaluator.py](file:///c:/dev/RAG_TNS/src/evaluation/evaluator.py), [report_generator.py](file:///c:/dev/RAG_TNS/src/evaluation/report_generator.py) | Fixed 7-document / 37-question benchmark, controlled indexing, IR & generation metrics, JSON/CSV report generation. |
| Services & UI | [app.py](file:///c:/dev/RAG_TNS/app.py), `src/services/`, `pages/` | `@st.cache_resource` backend container, JSON chat/query persistence, and 6-page dark-themed Streamlit interface with Plotly charts. |
