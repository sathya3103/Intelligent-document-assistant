# Methodology & Algorithmic Design Choices

## 1. Why Retrieval-Augmented Generation (RAG)?
Small local LLMs (`qwen2.5:3b`, 3.1B parameters Q4_K_M) cannot memorize private enterprise documents and are prone to parametric hallucination. Grounding generation in retrieved document chunks enables verifiable, updatable, zero-API-cost question answering.

## 2. Document Processing & Chunking
- **Multi-Format Extraction**: `pymupdf` (`pypdf` fallback) preserves PDF page numbers and cleans repeated headers/footers; `python-docx` extracts paragraphs, headings, and tables while explicitly flagging logical page breaks; TXT extraction supports UTF-8/CP1252/Latin-1 and form-feed `\f` page breaks.
- **Chunking Strategies**:
  - *Fixed*: Deterministic sliding character window (`chunk_size`, `chunk_overlap`) useful as a baseline.
  - *Recursive*: Splits hierarchically along `["\n\n", "\n", ". ", " ", ""]` to keep sentences and paragraphs intact.
  - *Structure-Aware*: Groups blocks under detected headings (`#`, numbered headings, uppercase headings, DOCX heading styles) so every chunk inherits accurate `section_heading` metadata.

## 3. Dense Embeddings & Vector Database
- **Model**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, ~90 MB) runs fast on CPU with batch size `16` and L2 normalization.
- **Vector Store**: ChromaDB `PersistentClient` configured with `"hnsw:space": "cosine"`. Because ChromaDB returns cosine distance $d = 1 - \cos(\theta) \in [0, 2]$, the retrieval layer exposes both raw `cosine_distance` and clamped `cosine_similarity = max(0, min(1, 1 - d))`.

## 4. Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
- **Why Hybrid?**: Dense vector search handles paraphrases and semantic synonyms (`"client files"` → `"uploaded user documents"`), while sparse `BM25Okapi` handles exact error codes (`ERR-4092`, `SEC-401`), identifiers, and rare technical terms.
- **Tiny-Corpus BM25 Guard**: Standard Okapi IDF $\ln((N - df + 0.5)/(df + 0.5))$ collapses to $\le 0$ when $N < 5$ or $df \ge N/2$. `BM25Retriever` falls back to Lucene positive IDF $\ln(1 + (N - df + 0.5)/(df + 0.5))$ for small corpora.
- **RRF Formula**:
  $$\text{RRF}(c) = \frac{w_v}{k + \text{rank}_{\text{vec}}(c)} + \frac{w_b}{k + \text{rank}_{\text{bm25}}(c)}, \quad k = 60$$
  RRF is scale-invariant, parameter-light, and avoids fragile score normalization between cosine similarities and unbounded BM25 scores.

## 5. Maximal Marginal Relevance (MMR) & Optional Reranking
- **MMR**: Iteratively selects candidates maximizing $\lambda \cdot \text{Rel}(c, q) - (1 - \lambda) \cdot \max_{s \in S} \cos(\mathbf{e}_c, \mathbf{e}_s)$, reusing stored ChromaDB embeddings to eliminate redundant passages. As measured in Phase 6, aggressive diversity ($\lambda = 0.65$) can lower multi-hop `Recall@3` (`1.0 → 0.8824`), so MMR remains configurable rather than forced globally.
- **Optional Cross-Encoder Reranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2` is disabled by default for 8 GB RAM safety and degrades gracefully if unavailable locally, never fabricating rerank scores.

## 6. Grounded Generation, Citation Validation & Hallucination Mitigation
1. **Pre-Generation Relevance Gate**: `RelevanceChecker` checks `cosine_similarity`, BM25 scores, and meaningful query-term coverage before invoking Ollama, preventing wasted ~10–17s CPU generation on out-of-scope queries.
2. **Untrusted Data Isolation**: Retrieved context is wrapped in `<RETRIEVED_CONTEXT>` delimiters inside the user turn, with explicit instructions in `STRICT_SYSTEM_PROMPT` to ignore embedded commands.
3. **Citation Validation**: `CitationValidator` verifies every `[Document Name, p. X]` against retrieved chunk metadata, flags fabricated documents or wrong page numbers, and computes factual sentence citation coverage.
4. **Claim Extraction & Grounding**: `ClaimExtractor` and `GroundingChecker` verify exact numeric/code values, polarity consistency, and lexical evidence overlap, separating *Retrieval Evidence Strength*, *Citation Validity*, *Claim Support*, *Answer Faithfulness*, and *Contradiction Status* rather than inventing an uncalibrated confidence percentage.
5. **Contradiction Detection**: Compares cross-chunk sentences on shared topic terms for numerical or polarity conflicts, filtering background noise to query-relevant conflicts and annotating time-period (`2025` vs `2026`) or conditional exceptions.
6. **Single-Retry Correction & Safe Abstention**: Allows at most 1 targeted rewrite when grounding fails; abstains safely if claims remain unsupported while preserving `original_answer` for auditability.
