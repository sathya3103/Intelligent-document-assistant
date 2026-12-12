# Intelligent Document Assistant — Reliable Advanced RAG

A modular, locally executable **Retrieval-Augmented Generation (RAG)** application for document intelligence. Built with Python, Streamlit, ChromaDB, BM25, Sentence Transformers and Ollama, with a focus on reliable retrieval, evidence-grounded answers, citation validation and safe abstention.

Designed and tested for a **Windows 11 laptop with 8 GB RAM and CPU-only execution**.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [System Architecture](#4-system-architecture)
5. [Technology Stack](#5-technology-stack)
6. [Application Modules](#6-application-modules)
7. [Installation and Setup](#7-installation-and-setup)
8. [Running the Application](#8-running-the-application)
9. [Testing](#9-testing)
10. [Evaluation and Benchmark Results](#10-evaluation-and-benchmark-results)
11. [Project Structure](#11-project-structure)
12. [Known Limitations](#12-known-limitations)
13. [Future Enhancements](#13-future-enhancements)
14. [Documentation](#14-documentation)

---

## 1. Overview

The Intelligent Document Assistant allows users to upload documents and ask questions using natural language.

Instead of relying only on a language model's pretrained knowledge, the system retrieves relevant information from uploaded documents and uses that evidence to generate answers.

It incorporates a reliability layer to assess retrieved evidence, validate citations, examine individual claims and identify contradictions.

**Core technologies:**

- Local LLM: Ollama — `qwen2.5:3b`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: ChromaDB
- Lexical retrieval: BM25Okapi
- Retrieval fusion: Reciprocal Rank Fusion (RRF)
- Application interface: Streamlit

## 2. Problem Statement

Basic document question-answering systems can have several reliability problems:

- Dense-only retrieval may miss exact identifiers, error codes and policy terms.
- Poor document extraction can silently lose information.
- Generated answers may contain unsupported statements.
- Citations may refer to incorrect document pages.
- Language models may answer questions even when the documents do not contain sufficient evidence.
- Contradictory information across documents may go unnoticed.

### Proposed Solution

This project combines hybrid retrieval with evidence-based generation and independent reliability checks.

| Problem | Proposed approach |
|---|---|
| Missed exact keywords | BM25 lexical retrieval |
| Weak semantic retrieval | Dense vector retrieval |
| Inconsistent ranking | Reciprocal Rank Fusion |
| Redundant retrieved chunks | Optional MMR |
| Unsupported answers | Evidence sufficiency checking |
| Invalid citations | Citation validation |
| Unsupported factual claims | Claim-level grounding |
| Conflicting document information | Contradiction detection |
| Insufficient evidence | Safe abstention |

## 3. Key Features

### Document ingestion
- Supports PDF, DOCX and TXT files.
- PDF extraction using PyMuPDF with a `pypdf` fallback.
- DOCX extraction using `python-docx`.
- Multi-encoding TXT processing.
- SHA-256-based duplicate detection.
- Document metadata extraction and page tracking.
- Persistent storage using ChromaDB and SQLite.

### Configurable document chunking
Supports three chunking strategies:

- Fixed-size chunking
- Recursive chunking
- Structure-aware chunking

Preserves document identifiers, filenames, page numbers, chunk indices and source metadata.

### Hybrid retrieval
Combines:
- Dense vector retrieval using ChromaDB.
- Sparse lexical retrieval using BM25Okapi.
- Reciprocal Rank Fusion for combining rankings.
- Optional Maximal Marginal Relevance.
- Optional cross-encoder reranking.

### Reliability and grounded generation
- Evidence sufficiency checking before generation.
- Isolation of retrieved content as untrusted context.
- Citation validation.
- Atomic claim extraction and verification.
- Claim-level grounding checks.
- Contradiction detection.
- Single-retry answer correction.
- Safe abstention when evidence is insufficient.

### Evaluation framework
- Fixed 37-question evaluation dataset.
- Retrieval strategy comparison.
- End-to-end answer evaluation.
- Citation and grounding metrics.
- JSON and CSV report generation.

### Streamlit application

The application contains six pages:

| Page | Functionality |
|---|---|
| Dashboard | Document statistics, chunk information, latency and system health |
| Document Management | Upload, search, inspect, re-index and delete documents |
| AI Chat Assistant | Multi-turn document question answering |
| Retrieval Explorer | Inspect retrieval rankings, scores and strategy comparisons |
| Evaluation Dashboard | Run benchmarks and inspect evaluation results |
| Settings | Manage runtime configuration |

## 4. System Architecture

The application follows a modular pipeline separating ingestion, retrieval, generation and reliability validation.

```mermaid
flowchart TD
    A["PDF / DOCX / TXT Upload"] --> B["Document Loader"]
    B --> C["Text Cleaning"]
    C --> D["Document Chunking"]
    D --> E["Embedding Engine"]
    E --> F[("ChromaDB")]
    D --> G[("SQLite Document Registry")]

    H["User Question"] --> I["Hybrid Retriever"]
    F --> I
    I --> J["Vector Retrieval"]
    I --> K["BM25 Retrieval"]
    J --> L["RRF Fusion"]
    K --> L
    L --> M["Optional MMR / Reranking"]
    M --> N["Evidence Sufficiency Check"]

    N -->|Insufficient Evidence| O["Safe Abstention"]
    N -->|Sufficient Evidence| P["Ollama LLM"]
    P --> Q["Citation Validation"]
    Q --> R["Claim Extraction and Grounding"]
    R --> S["Contradiction Detection"]
    S --> T["Verified Answer / Correction"]
```

### Reliability pipeline

The reliability components perform different checks:

| Component | Responsibility |
|---|---|
| RelevanceChecker | Assesses whether retrieved evidence is sufficient |
| CitationValidator | Checks citation references against retrieved sources |
| ClaimExtractor | Identifies atomic factual claims |
| GroundingChecker | Evaluates claim support against evidence |
| ContradictionDetector | Identifies conflicting information |

These checks are reported independently rather than being presented as a single calibrated confidence probability.

For more information, see [System Architecture](docs/ARCHITECTURE.md) and [Methodology](docs/METHODOLOGY.md).

## 5. Technology Stack

| Component | Technology | Verified version / configuration |
|---|---|---|
| Programming language | Python | 3.13.14 |
| UI framework | Streamlit | 1.68.0 |
| Data processing | Pandas | 3.1.2 |
| Visualization | Plotly | 7.2.0 |
| Local LLM | Ollama | Client 0.32.4 |
| LLM model | Qwen 2.5 | 3B Q4_K_M |
| Embeddings | Sentence Transformers | 6.3.0 |
| Embedding model | all-MiniLM-L6-v2 | CPU |
| Vector database | ChromaDB | 1.5.9 |
| Sparse retrieval | rank-bm25 | 0.2.2 |
| PDF processing | PyMuPDF / pypdf | 2.2 / 7.3.1 |
| DOCX processing | python-docx | 1.2.0 |
| Configuration | Pydantic | 2.14.4 |
| Testing | pytest | 9.2.0 |

Refer to `requirements.txt` for the project's dependency specifications.

## 6. Application Modules

| Module | Responsibility |
|---|---|
| `ingestion` | Document loading, cleaning, metadata extraction and chunking |
| `embeddings` | CPU-based embedding generation |
| `vectorstore` | ChromaDB management and SQLite document registry |
| `retrieval` | Vector search, BM25, RRF, MMR and reranking |
| `generation` | Ollama integration, prompts and answer generation |
| `reliability` | Evidence, citation, claim and contradiction validation |
| `evaluation` | Benchmark execution and metric calculation |
| `services` | Application, chat, dashboard and evaluation services |
| `utils` | Logging and common utilities |

## 7. Installation and Setup

### Prerequisites

- Windows 11
- Python 3.13
- Git
- Ollama for local language model inference
- Sufficient free disk space for Python dependencies and model downloads

### Step 1: Clone the repository

```powershell
git clone https://github.com/sathya3103/Intelligent-document-assistant.git
cd Intelligent-document-assistant
```

### Step 2: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3: Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Configure environment variables (optional)

```powershell
Copy-Item .env.example .env
```

The example configuration contains the application's default settings. Adjust them when necessary.

### Step 5: Install and configure Ollama

Download Ollama for Windows:

https://ollama.com/download

Pull the default model:

```powershell
ollama pull qwen2.5:3b
```

Start the Ollama server:

```powershell
ollama serve
```

The default local endpoint is:

```text
http://127.0.0.1:11434
```

Keep Ollama running while using live LLM functionality.

## 8. Running the Application

Start the Streamlit application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address displayed in the terminal, normally:

```text
http://localhost:8501
```

## 9. Testing

### Run unit and UI tests

These tests do not require a live Ollama server:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not integration"
```

### Run live Ollama integration tests

Start Ollama first, then execute:

```powershell
.\.venv\Scripts\python.exe -m pytest -m integration
```

### Evaluation commands

Run retrieval-only evaluation:

```powershell
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, run_retrieval=True, run_generation=False); print(r['_filepath'])"
```

Run complete retrieval, generation and reliability evaluation:

```powershell
.\.venv\Scripts\python.exe -c "from config import AppConfig; from src.services.evaluation_service import execute_evaluation_and_save; cfg = AppConfig.load_with_overrides(); r = execute_evaluation_and_save(cfg.evaluation_dir, cfg, top_k=3, generation_strategy='hybrid', run_retrieval=True, run_generation=True); print(r['_filepath'])"
```

The complete evaluation requires a running Ollama server.

## 10. Evaluation and Benchmark Results

The following results are from the saved Phase 7 evaluation report:

`data/evaluation/reports/eval_20261211_182055_fb59fe.json`

### 10.1 Retrieval benchmark

Configuration:
- Top K: 3
- Answerable queries: 34
- Compared strategies: Vector-only, BM25-only, Hybrid RRF and Hybrid + MMR
- Cross-encoder reranking: Not executed; disabled by default

| Retrieval strategy | Recall@3 | MRR | Mean latency |
|---|---:|---:|---:|
| Vector-only | 1.0000 | 0.9853 | 13.49 ms |
| BM25-only | 0.9853 | 0.9804 | 2.22 ms |
| Hybrid RRF | 1.0000 | 0.9853 | 16.35 ms |
| Hybrid + MMR | 0.8824 | 0.9853 | 28.91 ms |
| Hybrid + Reranking | Not executed | Not executed | Not executed |

**Interpretation:** Vector-only and Hybrid RRF achieved the same Recall@3 and MRR in this benchmark. BM25 was faster, while MMR reduced recall in this particular configuration. Hybrid retrieval is retained to combine semantic and lexical retrieval capabilities, not because it outperformed every alternative on every metric.

### 10.2 Generation and reliability evaluation

Configuration:
- Total questions: 37
- Answerable questions: 34
- Unanswerable questions: 3
- LLM: Qwen 2.5 3B
- Retrieval strategy: Hybrid RRF

| Metric | Result |
|---|---:|
| Answer correctness | 0.8529 |
| Answer relevance | 0.7981 |
| Citation precision | 1.0000 |
| Citation coverage | 0.5090 |
| Supported faithfulness rate | 0.1765 |
| Unanswerable abstention accuracy | 3/3 (1.0000) |
| Incorrect abstentions | 1/34 |
| Contradictions detected | 2/3 |

**Important metric distinctions:**

- Citation precision measures the validity of citations that were produced.
- Citation coverage measures how much of the evaluated answer content received citation support.
- Supported faithfulness rate reflects the stricter claim-support evaluation used by this project.
- Abstention accuracy measures correct refusal on unanswerable test questions.

A high citation precision does not imply complete citation coverage or complete factual grounding.

These results represent one benchmark run on the included evaluation corpus. They should not be interpreted as universal performance guarantees.

See [Evaluation Documentation](docs/EVALUATION.md) and the saved JSON/CSV reports under `data/evaluation/reports/`.

## 11. Project Structure

```text
Intelligent-document-assistant/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml
│
├── pages/
│   ├── chat.py
│   ├── dashboard.py
│   ├── documents.py
│   ├── evaluation.py
│   ├── retrieval_explorer.py
│   └── settings.py
│
├── src/
│   ├── ingestion/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── generation/
│   ├── reliability/
│   ├── evaluation/
│   ├── services/
│   └── utils/
│
├── data/
│   └── evaluation/
│       ├── corpus/
│       └── reports/
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── EVALUATION.md
│   ├── KNOWN_LIMITATIONS.md
│   ├── METHODOLOGY.md
│   ├── PROJECT_PRESENTATION.md
│   └── USER_GUIDE.md
│
└── tests/
    ├── test_app.py
    ├── test_chunking.py
    ├── test_citations.py
    ├── test_config.py
    ├── test_evaluation.py
    ├── test_generation.py
    ├── test_ingestion.py
    ├── test_retrieval.py
    └── test_vectorstore.py
```

Runtime uploads, processed data, local databases and vector-store contents are excluded from Git.

## 12. Known Limitations

The project has several known limitations:

- CPU-only inference can increase response latency.
- OCR for scanned PDFs is not currently implemented.
- DOCX page references are logical rather than physical page numbers.
- Cross-encoder reranking is optional and disabled by default due to resource constraints.
- Claim extraction and semantic grounding are heuristic and can produce false positives or false negatives.
- Contradiction detection depends on retrieved evidence and the supported evaluation cases.
- Evaluation results depend on the benchmark corpus, questions and model configuration.

See [Known Limitations](docs/KNOWN_LIMITATIONS.md) for additional details.

## 13. Future Enhancements

Potential directions for further development include:

- OCR integration for scanned documents.
- Improved semantic claim verification.
- Stronger cross-document contradiction analysis.
- Better citation coverage and evidence attribution.
- Additional evaluation datasets and broader benchmark coverage.
- Optimized retrieval and generation latency.
- More robust multilingual document support.

These are proposed enhancements, not claims about existing functionality.

## 14. Documentation

| Document | Description |
|---|---|
| [System Architecture](docs/ARCHITECTURE.md) | Components and system architecture |
| [Methodology](docs/METHODOLOGY.md) | Retrieval, generation and reliability algorithms |
| [Evaluation](docs/EVALUATION.md) | Benchmark methodology and results |
| [User Guide](docs/USER_GUIDE.md) | Application usage instructions |
| [Known Limitations](docs/KNOWN_LIMITATIONS.md) | Current limitations and constraints |
| [Project Presentation](docs/PROJECT_PRESENTATION.md) | Capstone presentation material and viva questions |

---

## Project Information

**Project:** Intelligent Document Assistant — Reliable Advanced RAG  
**Category:** Artificial Intelligence / Machine Learning / Natural Language Processing  
**Application:** Local document question answering  
**Repository:** [GitHub — Intelligent Document Assistant](https://github.com/sathya3103/Intelligent-document-assistant)

Built as a final-year Computer Science and Engineering project.

