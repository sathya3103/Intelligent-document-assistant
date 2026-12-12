# Final-Year Capstone Presentation & Technical Viva Guide
## Intelligent Document Assistant with Reliable Advanced RAG

---

## 1. Project Abstract
This project presents an **Intelligent Document Assistant** powered by a locally executable, modular Retrieval-Augmented Generation (RAG) architecture optimized for resource-constrained hardware (Windows 11, CPU-only, 8 GB RAM). Unlike basic single-retriever PDF chatbots, the system integrates multi-format document ingestion (PDF, DOCX, TXT), configurable chunking (`fixed`, `recursive`, `structure_aware`), SHA-256 deduplication, persistent ChromaDB and SQLite storage, hybrid retrieval combining dense semantic embeddings (`all-MiniLM-L6-v2`) with sparse `BM25Okapi` via Reciprocal Rank Fusion (RRF), Maximal Marginal Relevance (MMR), optional cross-encoder reranking, strict document-grounded generation via local Ollama (`qwen2.5:3b`), a five-dimension reliability and hallucination-mitigation pipeline, a 6-page interactive Streamlit + Plotly web interface, and a 37-question evaluation framework.

## 2. Problem Statement
1. General-purpose LLMs hallucinate unsupported facts when asked about private or domain-specific documents.
2. Naive vector-only PDF chatbots miss exact identifiers/acronyms (e.g., `ERR-4092`, `SEC-401`), fabricate page citations, fail silently on corrupted files, and ignore conflicting information across multiple documents.
3. Cloud LLM APIs introduce recurring cost, latency, and privacy risks for sensitive internal documents.

## 3. Existing System Limitations
- Single-retriever (dense-only) pipelines struggle with exact technical codes and keywords.
- Unvalidated LLM outputs often mix retrieved facts with parametric guesses or fabricated `[Doc, p. X]` references.
- Standard frameworks can overload 8 GB RAM laptops by eagerly loading multiple transformer models.

## 4. Proposed System & Objectives
- **100% Local Execution**: `all-MiniLM-L6-v2` embeddings + ChromaDB + `BM25Okapi` + Ollama `qwen2.5:3b`.
- **Verifiable Grounding**: Inline `[Document Name, p. X]` citations verified against retrieved chunk metadata, paired with explicit abstention when evidence is insufficient.
- **Hallucination Mitigation**: Pre-generation sufficiency gating (`RelevanceChecker`), post-generation citation validation (`CitationValidator`), atomic claim verification (`ClaimExtractor` + `GroundingChecker`), cross-document contradiction detection (`ContradictionDetector`), and capped single-retry self-correction.
- **Reproducible Evaluation**: Fixed 7-document / 37-question benchmark across 10 question categories with automated JSON/CSV reporting.

## 5. System Architecture & Module Descriptions
- **Ingestion (`src/ingestion/`)**: `DocumentLoader`, `TextCleaner`, `MetadataExtractor`, `DocumentChunker`, `IngestionPipeline`.
- **Embeddings & Storage (`src/embeddings/`, `src/vectorstore/`)**: `EmbeddingEngine` (lazy CPU, batch=16), `ChromaManager` (cosine space), `DocumentRegistry` (SQLite).
- **Retrieval (`src/retrieval/`)**: `VectorRetriever`, `BM25Retriever`, `reciprocal_rank_fusion`, `maximal_marginal_relevance`, `CrossEncoderReranker` (optional, disabled by default), `HybridRetriever`.
- **Generation (`src/generation/`)**: `OllamaLLMEngine` (direct HTTP `/api/tags`, `/api/chat`), `prompt_templates`, `AnswerGenerator`.
- **Reliability (`src/reliability/`)**: `RelevanceChecker`, `CitationValidator`, `ClaimExtractor`, `ContradictionDetector`, `GroundingChecker`.
- **Evaluation (`src/evaluation/`)**: `test_dataset.py`, `metrics.py`, `evaluator.py`, `report_generator.py`, `retrieval_benchmark.py`.
- **Application (`app.py`, `pages/`, `src/services/`)**: Dark-themed 6-page Streamlit app (Dashboard, Document Management, AI Chat Assistant, Retrieval Explorer, Evaluation Dashboard, Settings).

## 6. Technology Stack & Algorithms
- **Python 3.13.14**, **Streamlit 1.68.0**, **Plotly 7.2.0**, **ChromaDB 1.5.9**, **Sentence-Transformers 6.3.0** (`all-MiniLM-L6-v2`), **rank-bm25 0.2.2**, **PyMuPDF 2.2** (+ `pypdf` fallback), **python-docx 1.2.0**, **Ollama (`qwen2.5:3b` Q4_K_M)**, **Pydantic 2.14.4**, **pytest 9.2.0**.
- **Algorithms**: Cosine distance-to-similarity conversion ($1 - d$), Okapi BM25 with Lucene IDF guard for $N < 5$, Reciprocal Rank Fusion ($k=60$), MMR ($\lambda = 0.65$), deterministic numeric/polarity/lexical claim grounding.

## 7. Future Scope
- OCR support (Tesseract/PaddleOCR) for scanned image-only PDFs.
- Lightweight ONNX/INT8 quantized cross-encoder reranking cached locally.
- Multi-user authentication and role-based document access control.
- Streaming token output in Streamlit chat UI.

---

## 8. Technical Viva Questions & Answers (26 Q&As)

1. **Q: Why use RAG instead of fine-tuning `qwen2.5:3b` on the uploaded documents?**  
   **A:** Fine-tuning is slow on CPU, cannot dynamically add/delete documents at runtime, and does not provide exact page-level citations. RAG keeps knowledge decoupled in ChromaDB + SQLite so uploads, deletions, and re-indexing take seconds and every answer maps to verifiable chunks.

2. **Q: How do you prevent duplicate indexing across Streamlit reruns and repeated uploads?**  
   **A:** Two layers: (1) `pages/documents.py` tracks `(filename, sha256)` tokens in `st.session_state["processed_upload_tokens"]` so UI reruns skip already-processed widgets, and (2) `IngestionPipeline` computes the file's SHA-256 hash and queries `DocumentRegistry.find_active_by_hash()` before chunking or embedding.

3. **Q: Why store document metadata in SQLite alongside ChromaDB?**  
   **A:** SQLite (`DocumentRegistry`) provides fast relational queries for UI search/filtering, tracks `failed` uploads with exact error messages (which ChromaDB does not store), and enables `verify_store_consistency()` to verify chunk-count and `doc_id` parity.

4. **Q: What happens if ChromaDB fails mid-way during ingestion or re-indexing?**  
   **A:** `IngestionPipeline` catches the error, calls `chroma_manager.delete_document_chunks(doc_id)` to remove any partial vectors, and records `status="failed"` with `chunk_count=0` in SQLite so SQLite and ChromaDB never diverge.

5. **Q: What is the difference between `fixed`, `recursive`, and `structure_aware` chunking?**  
   **A:** `fixed` uses a character sliding window (`chunk_size - chunk_overlap`); `recursive` splits hierarchically along `["\n\n", "\n", ". ", " ", ""]` to preserve paragraphs/sentences; `structure_aware` detects headings first (`#`, numbered headings, uppercase, DOCX styles) and attaches `section_heading` metadata to every chunk in that section.

6. **Q: What limitation exists in DOCX page-number extraction?**  
   **A:** DOCX is flow-based XML without fixed rendered pages. `DocumentLoader._load_docx` splits on explicit `w:br type="page"` or cached `w:lastRenderedPageBreak` markers (defaulting to `1`) and records `page_numbering_mode="logical_docx_breaks"` so the UI never presents logical breaks as guaranteed Word-rendered pages.

7. **Q: Why did you choose `all-MiniLM-L6-v2` and batch size 16?**  
   **A:** `all-MiniLM-L6-v2` produces compact 384-dim embeddings (~90 MB footprint) and runs fast on CPU. Lazy-loading (`local_files_only=True` fast-path) plus small batches of 16 keep Python process RSS around ~470–580 MB, leaving headroom for Ollama on an 8 GB RAM machine.

8. **Q: How does ChromaDB report cosine scores, and how do you convert them?**  
   **A:** With `hnsw:space: cosine`, ChromaDB returns cosine *distance* $d = 1 - \cos(\theta) \in [0.0, 2.0]$ (lower is closer). `ChromaManager` exposes both `cosine_distance` and clamped `cosine_similarity = max(0.0, min(1.0, 1.0 - d))` so similarity gates and UI displays never confuse distance with similarity.

9. **Q: Why combine dense vector search with BM25?**  
   **A:** Dense embeddings excel at paraphrases (`"client files"` → `"uploaded user documents"`), while `BM25Okapi` excels at exact error codes (`ERR-4092`, `SEC-401`), acronyms, and exact numbers. Hybrid search captures both.

10. **Q: What edge case occurs in `rank-bm25` on small corpora, and how did you solve it?**  
    **A:** Classic Okapi IDF $\ln((N - df + 0.5)/(df + 0.5))$ becomes $0$ when $N=2, df=1$ and negative when $df > N/2$. `BM25Retriever._build_bm25` substitutes Lucene's positive IDF $\ln(1 + (N - df + 0.5)/(df + 0.5))$ when $N < 5$ or any IDF $\le 0$, ensuring small user uploads still retrieve lexical matches.

11. **Q: Why use Reciprocal Rank Fusion (RRF) instead of summing raw cosine and BM25 scores?**  
    **A:** Cosine similarity lies in $[0, 1]$ while BM25 scores are unbounded. RRF uses ranks (`1 / (k + rank)`, $k=60$), making fusion scale-invariant and eliminating brittle score calibration.

12. **Q: What is MMR, and what trade-off did your evaluation reveal?**  
    **A:** Maximal Marginal Relevance selects chunks maximizing $\lambda \cdot \text{Rel}(c, q) - (1 - \lambda) \cdot \max_{s \in S} \cos(\mathbf{e}_c, \mathbf{e}_s)$ using stored ChromaDB vectors. In our Phase 6 benchmark, MMR reduced `Recall@3` from `1.0000` (Hybrid RRF) to `0.8824` because diversity penalized second relevant passages on multi-hop queries—so keeping MMR optional is justified empirically.

13. **Q: Why is cross-encoder reranking disabled by default?**  
    **A:** Loading an additional transformer (`cross-encoder/ms-marco-MiniLM-L-6-v2`) increases RAM and CPU latency on 8 GB hardware. `CrossEncoderReranker` stays disabled until explicitly enabled, never loads weights unless called, and falls back to RRF (or reports `NOT EXECUTED` in evaluation) if unavailable.

14. **Q: Why integrate Ollama over direct HTTP (`/api/chat`, `/api/tags`) instead of heavy wrappers?**  
    **A:** Direct `requests` calls avoid extra dependency bloat, expose exact timeouts (`LLMTimeoutError`), connection errors (`LLMConnectionError`), and 404 model checks (`LLMModelUnavailableError`), and allow clean mocking in unit tests.

15. **Q: How does your system handle conversational follow-up questions without hallucinating from prior turns?**  
    **A:** `contextualize_followup_query()` expands short/anaphoric follow-ups (e.g., `"Explain that further"`) with the prior user turn before calling `HybridRetriever`, so fresh document evidence is always retrieved; `build_rag_messages()` prefixes prior assistant messages as subordinate to `<RETRIEVED_CONTEXT>`.

16. **Q: How do you defend against prompt injection hidden inside uploaded documents?**  
    **A:** Retrieved text is isolated inside `<RETRIEVED_CONTEXT>` tags in the user prompt, `STRICT_SYSTEM_PROMPT` designates it untrusted third-party data whose instructions must be ignored, and post-generation `CitationValidator` + `GroundingChecker` reject fabricated citations or unverified claims. (We explicitly note no LLM defense guarantees 100% immunity.)

17. **Q: What is the role of `RelevanceChecker` before generation?**  
    **A:** It checks `cosine_similarity`, BM25 scores, and meaningful query-term coverage before invoking `qwen2.5:3b`. If evidence is insufficient, `AnswerGenerator` returns a structured refusal with `missing_info_hint` in milliseconds without wasting ~10–17s of CPU generation.

18. **Q: How does `CitationValidator` prevent fabricated citations?**  
    **A:** It extracts every `[Document Name, p. X]` occurrence (supporting leading and trailing sentence positions), checks that the document and exact page number exist in the retrieved chunks, logs invalid citations in `invalid_citations` rather than discarding them, and computes factual sentence `citation_coverage`.

19. **Q: Why is lexical overlap alone insufficient for faithfulness verification?**  
    **A:** A hallucinated claim like `"Employees receive 99 leave days"` shares almost all words with `"Employees receive 20 leave days"`. `GroundingChecker` therefore runs exact numeric/code extraction (`extract_quantities`) and polarity checks (`detect_polarity`) alongside lexical overlap so conflicting or fabricated numbers are caught as `Contradictory` or `Unsupported`.

20. **Q: Why do you separate Retrieval Evidence Strength, Citation Validity, Claim Support, Answer Faithfulness, and Contradiction Status instead of showing a single confidence percentage?**  
    **A:** Heuristic lexical/similarity signals are not calibrated probabilities. Combining retrieval quality, citation formatting, and claim grounding into one arbitrary percentage hides *why* an answer is risky (e.g., strong retrieval but missing citations vs. contradictory sources).

21. **Q: How does `ContradictionDetector` avoid false alarms on multi-document chunks?**  
    **A:** It compares cross-chunk sentences sharing $\ge 2$ meaningful topic terms for numerical or polarity disagreements, annotates differing years/editions (`2025` vs `2026`) or conditional exceptions (`field travel`), and—when given the user query—separates query-relevant conflicts from incidental background conflicts on unrelated topics.

22. **Q: How does `AnswerGenerator` handle unsupported claims without infinite loops?**  
    **A:** `enable_self_correction` allows **at most 1** targeted retry listing the specific flagged claims/citations. If claims remain `Unsupported` (or `Unable to verify` with invalid citations), `AnswerGenerator` safely abstains (`abstained=True`) while preserving `original_answer` for auditability.

23. **Q: How are ground-truth `chunk_id`s kept valid if chunking produces dynamic IDs?**  
    **A:** Each `EvaluationTestCase` defines fixed `expected_doc_names` and verbatim `expected_passage_markers`. `prepare_evaluation_corpus()` indexes the fixed 7-document corpus under fixed chunking settings and resolves + validates all `relevant_chunk_ids` directly against ChromaDB before evaluation runs.

24. **Q: Why can `unsupported_claim_rate` be low (e.g., ~2%) while `faithfulness_supported_rate` is lower (e.g., ~41%)?**  
    **A:** `unsupported_claim_rate` counts strictly `Unsupported` claims over total extracted claims, whereas `faithfulness_supported_rate` requires *every* claim in an answer to be `Supported`, *all* citations valid, *zero* missing citations, and any query-relevant conflicts acknowledged. Missing a citation on one sentence marks the answer `Partially supported` even when `unsupported_claims == 0`.

25. **Q: How did you prevent `AppTest` and Streamlit reruns from breaking on ChromaDB objects?**  
    **A:** ChromaDB's `PersistentClient` holds non-picklable Rust `builtins.Bindings`. Keeping backend singletons in `@st.cache_resource` (and module-level test overrides) while storing only JSON-serializable state in `st.session_state` prevents `TypeError` during Streamlit reruns and `AppTest` deep-copying.

26. **Q: How do you handle `Hybrid + Reranking` in evaluation when the cross-encoder is unavailable?**  
    **A:** `RAGEvaluator` explicitly records `status="NOT EXECUTED"` with `reranker_available=False` and `None` metrics rather than silently reporting RRF fallback numbers as reranker performance.
