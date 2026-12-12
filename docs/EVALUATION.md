# RAG Evaluation Framework (Phase 6)

## 1. Architecture & Methodology

The Phase 6 evaluation framework (`src/evaluation/`) benchmarks the exact production RAG components without maintaining a separate pipeline:

- **Fixed Evaluation Corpus (`data/evaluation/corpus/`)**: 7 versioned domain documents covering employee handbook policies, legacy 2025 benefits, IT security, hybrid/remote work guidelines, RAG system architecture, Q4 FY2025 financials, and operations FAQs.
- **Curated Benchmark (`src/evaluation/test_dataset.py`)**: `DATASET_VERSION = "1.0.0"`, containing **37 manually curated questions** across 10 categories:
  - Simple factual (`6`)
  - Numerical (`4`)
  - Date-based (`3`)
  - Policy (`4`)
  - Multi-hop (`5`)
  - Comparison (`3`)
  - Paraphrased (`3`)
  - Keyword-mismatch (`3`)
  - Unanswerable (`3`)
  - Contradictory evidence (`3`)
- **Controlled Ground-Truth Resolution**: `prepare_evaluation_corpus()` indexes the fixed corpus into a dedicated ChromaDB collection (`eval_corpus_v1`, `structure_aware`, `chunk_size=360`, `chunk_overlap=40`), maps each test case's verbatim passage markers to actual `doc_id` and `chunk_id` values, and validates every ground-truth reference before execution.
- **Pipeline (`src/evaluation/evaluator.py`)**:
  1. Validates corpus SHA-256 fingerprint and ground-truth chunk IDs.
  2. Warms up `sentence-transformers/all-MiniLM-L6-v2` separately from timed runs.
  3. Evaluates all 5 retrieval strategies (`Vector-only`, `BM25-only`, `Hybrid (RRF)`, `Hybrid + MMR`, `Hybrid + Reranking`) over the same answerable cases and `K`. When the cross-encoder reranker is disabled or unavailable, `Hybrid + Reranking` is explicitly marked `NOT EXECUTED` (never mislabeling RRF fallback).
  4. Checks Ollama availability, warms up `qwen2.5:3b` separately, runs `AnswerGenerator.generate_answer()` sequentially across all 37 questions, and runs `CitationValidator` + `GroundingChecker` + `ContradictionDetector`.
  5. Saves JSON, retrieval CSV, and per-case CSV reports under `data/evaluation/reports/`.

---

## 2. Metric Definitions & Formulas

### Retrieval Metrics
- **Precision@K**:
  $$\text{Precision@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{K}$$
- **Recall@K**:
  $$\text{Recall@K} = \frac{|\text{Retrieved}_{1..K} \cap \text{Relevant}|}{|\text{Relevant}|}$$
- **Mean Reciprocal Rank (MRR)**:
  $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$
  where $\text{rank}_q$ is the 1-based position of the first relevant chunk within top-$K$ (or $0$ if none found).
- **Hit Rate@K**: Fraction of queries with at least one relevant chunk in top-$K$.
- **Context Relevance (heuristic)**: Fraction of retrieved chunks whose cosine similarity $\ge \text{similarity\_threshold}$ (or positive BM25 score with meaningful query-term overlap for BM25-only hits).
- **Latency**: Mean, median ($n \ge 2$), and P95 ($n \ge 5$) in milliseconds, measured independently from model warm-up and LLM generation.

### Generation & Reliability Metrics
- **Answer Correctness (deterministic key-fact recall)**: Fraction of manually curated `expected_key_facts` matched in the generated answer (computed across answerable questions; abstained answers score `0.0`).
- **Answer Relevance (heuristic)**: Meaningful query-term coverage in the answer for answerable cases; `1.0` for proper abstention on unanswerable cases (`0.0` if hallucinated).
- **Faithfulness**: Reuse of `GroundingChecker` labels (`Supported`, `Partially supported`, `Unsupported`, `Contradictory`, `Unable to verify`).
- **Citation Precision & Coverage**:
  $$\text{Citation Precision} = \frac{\text{Valid Citations}}{\text{Valid Citations} + \text{Invalid Citations}}, \quad \text{Coverage} = \frac{\text{Cited Factual Sentences}}{\text{Total Factual Sentences}}$$
- **Unsupported Claim Rate**: $\text{Unsupported Claims} / \text{Total Extracted Claims}$ (reported `None` if `0` claims extracted).
- **Abstention Metrics**: Separates `correct_abstentions` (unanswerable questions safely refused) from `incorrect_abstentions` (answerable questions erroneously refused) and `answered_unanswerable`.
- **Contradiction Detection**: Tracks `contradictions_in_corpus_cases`, `contradictions_detected`, `missed_contradictions`, and `false_contradiction_warnings`.

---

## 3. Running Evaluation (PowerShell)

### Retrieval-Only Evaluation (No Ollama Required)
```powershell
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, run_retrieval=True, run_generation=False); print(r['_filepath'])"
```

### Complete Retrieval + Generation Evaluation (Requires Running Ollama `qwen2.5:3b`)
```powershell
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, generation_strategy='hybrid', run_retrieval=True, run_generation=True); print(r['_filepath'])"
```

### Interactive Evaluation Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Navigate to **Evaluation Dashboard** to trigger runs, inspect per-question cases, view Plotly charts, and export JSON/CSV reports.

### Running Evaluation Tests
```powershell
# Unit tests (mocked LLM)
.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -m "not integration"

# Optional live Ollama subset test
.\.venv\Scripts\python.exe -m pytest tests/test_evaluation.py -m integration
```

---

## 4. Adding New Benchmark Questions
1. Add fixed source documents inside `data/evaluation/corpus/` (or reference existing files without altering earlier ground-truth passages).
2. Append an `EvaluationTestCase` entry to `EVALUATION_TEST_CASES` in `src/evaluation/test_dataset.py` with exact `expected_passage_markers`, `expected_key_facts`, and `category`.
3. Increment `DATASET_VERSION` and run `pytest tests/test_evaluation.py` to validate schema and ground-truth chunk resolution.

---

## 5. Measured Evaluation Results (Preserved Reports)

Both evaluation runs were executed on the fixed 7-document / 37-question corpus (`K=3`, `qwen2.5:3b`, `all-MiniLM-L6-v2`). Historical report `eval_20261211_180213_6e91dc.json` is preserved untouched alongside post-audit report `eval_20261211_182055_fb59fe.json`.

### Retrieval Comparison (`eval_20261211_182055_fb59fe.json`, `34` Answerable Queries)
| Strategy | Status | Precision@3 | Recall@3 | MRR | Hit Rate@3 | Context Relevance | Mean (ms) | Median (ms) | P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector-only | executed | 0.4608 | 1.0000 | 0.9853 | 1.0000 | 0.8529 | 13.49 | 13.67 | 15.69 |
| BM25-only | executed | 0.4510 | 0.9853 | 0.9804 | 1.0000 | 0.9216 | 2.22 | 2.08 | 2.93 |
| Hybrid (RRF) | executed | 0.4608 | 1.0000 | 0.9853 | 1.0000 | 0.7843 | 16.35 | 16.40 | 17.93 |
| Hybrid + MMR | executed | 0.3824 | 0.8824 | 0.9853 | 1.0000 | 0.6176 | 28.91 | 28.85 | 31.57 |
| Hybrid + Reranking | NOT EXECUTED | — | — | — | — | — | — | — | — |

### Generation & Reliability Comparison (Phase 6 Baseline vs. Phase 7 Post-Audit)
| Metric | Phase 6 (`eval_20261211_180213_6e91dc`) | Phase 7 (`eval_20261211_182055_fb59fe`) |
|---|---:|---:|
| Answer Correctness (answerable) | 0.7255 | **0.8529** |
| Answer Relevance | 0.6981 | **0.7981** |
| Keyword-Mismatch Correctness | 0.1667 | **0.6667** |
| Citation Precision | 0.8158 (7 invalid) | **1.0000 (0 invalid)** |
| Avg Citation Coverage | 0.7988 | 0.5090 |
| Faithfulness (`Supported` rate, answerable) | 0.4118 | 0.1765 |
| Unsupported Claim Rate | 0.0217 (1/46) | 0.1364 (9/66) |
| Unanswerable Abstention Accuracy | 3/3 (1.0000) | 3/3 (1.0000) |
| Incorrect Abstentions (answerable) | 5 | **1** |
| Expected Contradictions Detected | 2/3 | 2/3 |
| Mean Retrieval Latency (37 runs) | 43.55 ms | 58.95 ms |
| Mean Generation Latency (`qwen2.5:3b`) | 17363.27 ms | 21351.01 ms |

*Interpretation*: Updating context headers to `Cite as: [DocName, p. X]` and clarifying synonym/contradiction instructions eliminated all `[Source 1, p. 1]` invalid citations (`1.0000` citation precision), raised answer correctness to `0.8529`, and reduced false abstentions from `5` to `1` while maintaining `3/3` unanswerable safety. However, `qwen2.5:3b` frequently placed valid citations on a separate trailing line rather than inline inside each sentence (`missing_citations = 36`), reducing strict `citation_coverage` and `faithfulness_supported_rate`.

---

## 6. Known Limitations
- Key-fact recall and lexical grounding cannot detect subtle semantic inversions that share identical keywords unless optional LLM verification or human review is used.
- A 37-question fixed corpus measures controlled system behavior and regressions, not open-domain generalization.
- Cross-encoder reranking is omitted (`NOT EXECUTED`) unless explicitly enabled and locally cached.
