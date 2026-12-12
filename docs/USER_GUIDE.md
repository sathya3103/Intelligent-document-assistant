# User Guide — Intelligent Document Assistant

## 1. Installation & Environment Setup
1. Open PowerShell in the project root (`c:\dev\RAG_TNS`).
2. Create and activate the isolated virtual environment (already created if running from this workspace):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` if you want to customize default environment variables.

## 2. Ollama Setup & Model Download
1. Install Ollama for Windows from https://ollama.com/download.
2. Download the default local LLM (`qwen2.5:3b`):
   ```powershell
   ollama pull qwen2.5:3b
   ```
3. Start the headless Ollama HTTP server (`http://127.0.0.1:11434`):
   ```powershell
   ollama serve
   ```
   Verify it is responding:
   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags"
   ```

## 3. Starting the Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open the displayed URL (typically `http://localhost:8501`) in your browser.

## 4. Using Each Page
1. **Dashboard**: Monitor total/indexed/failed documents, chunk count, question count, average retrieval/generation/verification latencies, Plotly analytics, and Ollama/ChromaDB/Embedder health.
2. **Document Management**: Drag and drop `.pdf`, `.docx`, or `.txt` files. Duplicates (same SHA-256 hash) are automatically prevented. Search/filter documents, inspect JSON metadata, re-index after changing chunking settings, or delete documents with two-step confirmation.
3. **AI Chat Assistant**: Choose a retrieval strategy (`Hybrid`, `Vector-only`, `BM25-only`, `Hybrid + MMR`, `Hybrid + Reranking`), optionally filter specific documents, and ask questions. Expand **Reliability & Grounding Assessment** and **Source Citations & Excerpts** under any answer to verify `[Document Name, p. X]` passages and any contradiction notices.
4. **Retrieval Explorer**: Enter a query to inspect exact `Cosine Similarity`, `Cosine Distance`, `Dense Rank`, `BM25 Score/Rank`, `RRF Score`, `MMR Score`, and side-by-side latency across all 5 strategies.
5. **Evaluation Dashboard**: Run retrieval-only benchmarks (works even when Ollama is offline) or complete 37-question RAG evaluations, inspect per-case results, and export JSON/CSV reports.
6. **Settings**: Adjust LLM, embedding, chunking, retrieval, and reliability settings with Pydantic validation and persistent storage in `data/processed/settings.json`.
