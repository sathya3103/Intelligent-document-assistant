# Intelligent Document Assistant — Reliable Advanced RAG

A modular, 100% locally executable **Retrieval-Augmented Generation (RAG)** document intelligence application built with Python, Streamlit, ChromaDB, `BM25Okapi`, `sentence-transformers/all-MiniLM-L6-v2`, and local Ollama (`qwen2.5:3b`), engineered specifically for a Windows 11 laptop with 8 GB RAM and CPU-only execution.

---

## 1. Problem Statement & Proposed Solution

Basic PDF chatbots rely on naive dense-only vector lookup, miss exact error codes or policy identifiers, silently skip corrupted uploads, fabricate page citations, and answer unsupported questions using pretrained guesses.

This project solves those gaps with:
- **Multi-format, fault-tolerant ingestion** (PDF, DOCX, TXT) with SHA-256 deduplication and atomic SQLite + ChromaDB persistence.
- **Hybrid Retrieval** combining dense semantic search (`all-MiniLM-L6-v2` + ChromaDB), sparse lexical search (`BM25Okapi`), Reciprocal Rank Fusion (`RRF`), optional Maximal Marginal Relevance (`MMR`), and optional lazy cross-encoder reranking.
- **Strict Grounded Generation & Reliability Layer** featuring pre-generation evidence sufficiency gating, untrusted-context prompt-injection isolation, `[Document Name, p. X]` citation validation, atomic claim grounding, cross-document contradiction detection, single-retry correction, and safe abstention.
- **Reproducible 37-Question Evaluation Framework** benchmarking retrieval strategies and end-to-end generation/reliability with JSON & CSV exports.

---

## 2. Key Features

- **Multi-Format Ingestion**: PyMuPDF (`pypdf` fallback) for PDFs, `python-docx` for DOCX (explicitly flagging logical page breaks), and multi-encoding TXT with `\f` page tracking.
- **Configurable Chunking**: `fixed`, `recursive`, and `structure_aware` chunking preserving `doc_id`, `doc_name`, `page_number`, `chunk_index`, `section_heading`, and `source_location`.
- **Hybrid Retrieval + MMR + Optional Reranking**: Compares Vector-only, BM25-only, Hybrid (RRF), Hybrid + MMR, and optional Hybrid + Cross-Encoder Reranking (disabled by default for 8 GB RAM safety).
- **Five-Dimension Reliability Assessment**: Independently reports *Retrieval Evidence Strength*, *Citation Validity*, *Claim Support*, *Answer Faithfulness*, and *Contradiction Status* (never collapsing heuristics into fake calibrated probabilities).
- **Six-Page Dark-Themed Streamlit UI**:
  1. **Dashboard** — Real-time document, chunk, latency, and health analytics (Plotly).
  2. **Document Management** — Rerun-safe multi-file upload, search/filtering, metadata inspection, re-indexing, and confirmed deletion.
  3. **AI Chat Assistant** — Multi-turn Q&A with fresh evidence retrieval, distinct reliability badges, expandable excerpts, and offline Ollama resilience.
  4. **Retrieval Explorer** — Transparent inspection of cosine similarity vs. cosine distance, BM25 scores, ranks, RRF, MMR, and strategy latency comparison.
  5. **Evaluation Dashboard** — Retrieval & end-to-end benchmark runner, Plotly comparisons, per-case inspection, and JSON/CSV export.
  6. **Settings** — Pydantic-validated runtime configuration persisted to `data/processed/settings.json`.

---

## 3. Architecture

```
Upload (PDF/DOCX/TXT) ─▶ DocumentLoader ─▶ TextCleaner ─▶ DocumentChunker ─▶ EmbeddingEngine (CPU batch=16)
                                                                                    │
                                                                                    ▼
Question ─▶ HybridRetriever (Vector + BM25 + RRF + MMR) ◀────────────── ChromaDB + SQLite Registry
                │
                ▼
         RelevanceChecker ──(insufficient)──▶ Safe Refusal (no LLM call)
                │
           (sufficient)
                ▼
         Ollama (qwen2.5:3b) ─▶ CitationValidator + ClaimExtractor + ContradictionDetector + GroundingChecker
```

See [docs/ARCHITECTURE.md](file:///c:/dev/RAG_TNS/docs/ARCHITECTURE.md) and [docs/METHODOLOGY.md](file:///c:/dev/RAG_TNS/docs/METHODOLOGY.md) for detailed module diagrams and algorithmic explanations.

---

## 4. Technology Stack

| Component | Technology | Version (Verified) |
|---|---|---|
| Language | Python (CPU-only) | `3.13.14` |
| Frontend & Charts | Streamlit, Plotly, Pandas | `1.68.0`, `7.2.0`, `3.1.2` |
| Local LLM | Ollama (`qwen2.5:3b` Q4_K_M) | Client `0.32.4` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (`torch` CPU) | `6.3.0` (`torch 2.15.0`) |
| Vector Database | ChromaDB (`PersistentClient`, cosine space) | `1.5.9` |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi`) | `0.2.2` |
| Document Loaders | PyMuPDF, `pypdf`, `python-docx` | `2.2`, `7.3.1`, `1.2.0` |
| Config & Testing | Pydantic, `pytest` | `2.14.4`, `9.2.0` |

---

## 5. Installation & Setup (Windows 11 PowerShell)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment (Optional)
```powershell
Copy-Item .env.example .env
```

### 3. Install & Start Ollama (`qwen2.5:3b`)
1. Download Ollama for Windows: https://ollama.com/download
2. Pull the default 3B model:
   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Start the headless Ollama server on `http://127.0.0.1:11434`:
   ```powershell
   ollama serve
   ```

---

## 6. Running the Application & Evaluation

### Launch Streamlit Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Run Unit & UI Tests (No Live Ollama Required)
```powershell
.\.venv\Scripts\python.exe -m pytest -m "not integration"
```

### Run Optional Live Ollama Integration Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -m integration
```

### Run Retrieval or Complete 37-Question Evaluation
```powershell
# Retrieval-only (5 strategies, no Ollama required)
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, run_retrieval=True, run_generation=False); print(r['_filepath'])"

# Full Retrieval + Generation + Reliability evaluation (requires 'ollama serve')
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, generation_strategy='hybrid', run_retrieval=True, run_generation=True); print(r['_filepath'])"
```

---

## 7. Measured Benchmark Snapshot (`eval_20261211_182055_fb59fe.json`)
- **Retrieval (`K=3`, 34 answerable queries)**: Vector-only (`R@3=1.0000, MRR=0.9853, 13.49 ms`), BM25-only (`R@3=0.9853, MRR=0.9804, 2.22 ms`), Hybrid RRF (`R@3=1.0000, MRR=0.9853, 16.35 ms`), Hybrid + MMR (`R@3=0.8824, MRR=0.9853, 28.91 ms`), Hybrid + Reranking (`NOT EXECUTED` — disabled by default).
- **Generation & Reliability (37 queries, live `qwen2.5:3b` + Hybrid RRF)**: Answer Correctness `0.8529`, Answer Relevance `0.7981`, Citation Precision `1.0000` (`43` valid, `0` invalid), Unanswerable Abstention Accuracy `3/3` (`1.0000`), Incorrect Abstentions `1/34`, Contradictions Detected `2/3`.

---

## 8. Project Structure
```
RAG_TNS/
├── app.py                     # Streamlit entry point & sidebar navigation
├── config.py                  # Validated centralized configuration
├── requirements.txt           # Verified Python 3.13 dependencies
├── .env.example               # Sample environment configuration
├── .streamlit/config.toml     # Dark theme configuration
├── pages/                     # 6 Streamlit pages (dashboard, documents, chat, retrieval_explorer, evaluation, settings)
├── src/
│   ├── ingestion/             # DocumentLoader, TextCleaner, MetadataExtractor, DocumentChunker, IngestionPipeline
│   ├── embeddings/            # Lazy CPU EmbeddingEngine (all-MiniLM-L6-v2, batch=16)
│   ├── vectorstore/           # ChromaManager & SQLite DocumentRegistry
│   ├── retrieval/             # VectorRetriever, BM25Retriever, RRF fusion, MMR, CrossEncoderReranker, HybridRetriever
│   ├── generation/            # OllamaLLMEngine, prompt_templates, AnswerGenerator
│   ├── reliability/           # RelevanceChecker, CitationValidator, ClaimExtractor, ContradictionDetector, GroundingChecker
│   ├── evaluation/            # Fixed corpus dataset (37 cases), metrics, RAGEvaluator, JSON/CSV report generator
│   ├── services/              # BackendServices, ChatHistoryStore, dashboard & evaluation services, UI state
│   └── utils/                 # Structured rotating logs & file/memory helpers
├── data/evaluation/
│   ├── corpus/                # 7 fixed benchmark documents
│   └── reports/               # Saved JSON & CSV evaluation reports
├── docs/                      # ARCHITECTURE.md, METHODOLOGY.md, EVALUATION.md, USER_GUIDE.md, KNOWN_LIMITATIONS.md, PROJECT_PRESENTATION.md
└── tests/                     # Unit, UI (AppTest), and optional live Ollama integration tests
```

---

## 9. UI Verification & Screenshots Note
All 6 Streamlit pages and `app.py` were verified via `streamlit.testing.v1.AppTest` (`0` exceptions) and live HTTP probing (`200 ok` on `http://127.0.0.1:8501/_stcore/health`). Interactive browser screenshots could not be captured automatically in this CLI environment because Chrome remote debugging (`DevToolsActivePort`) and Playwright/Selenium were not active; launch `streamlit run app.py` locally to view the rendered dark interface.

---

## 10. Documentation & Further Reading
- [System Architecture](file:///c:/dev/RAG_TNS/docs/ARCHITECTURE.md)
- [Methodology & Algorithms](file:///c:/dev/RAG_TNS/docs/METHODOLOGY.md)
- [Evaluation Report & Metrics](file:///c:/dev/RAG_TNS/docs/EVALUATION.md)
- [User Guide](file:///c:/dev/RAG_TNS/docs/USER_GUIDE.md)
- [Known Limitations](file:///c:/dev/RAG_TNS/docs/KNOWN_LIMITATIONS.md)
- [Capstone Presentation & 26 Viva Q&As](file:///c:/dev/RAG_TNS/docs/PROJECT_PRESENTATION.md)
