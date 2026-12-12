"""Page 6: Settings with Pydantic validation, persistence, and reinitialization awareness."""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from config import AppConfig
from src.services.app_service import apply_runtime_settings
from src.services.ui_state import get_services, inject_custom_css, render_page_header

inject_custom_css()
render_page_header(
    "Settings",
    "Configure LLM, embedding, chunking, retrieval, and reliability parameters with validation and persistence.",
)

services = get_services()
cfg = services.config

if st.session_state.get("settings_reinit_warning"):
    st.warning(st.session_state["settings_reinit_warning"])
    if st.button("Reinitialize Cached Backend Now"):
        st.cache_resource.clear()
        st.session_state["settings_reinit_warning"] = None
        st.success("Backend resource cache cleared. Reinitializing on rerun.")
        st.rerun()

with st.form("settings_form"):
    tab_llm, tab_embed, tab_chunk, tab_ret, tab_rel = st.tabs(
        ["LLM (Ollama)", "Embeddings", "Chunking", "Retrieval", "Reliability"]
    )

    with tab_llm:
        ollama_base_url = st.text_input("Ollama Endpoint", value=cfg.ollama_base_url)
        ollama_model = st.text_input("Ollama Model Name", value=cfg.ollama_model)
        l1, l2, l3 = st.columns(3)
        llm_temperature = float(
            l1.slider("Temperature", min_value=0.0, max_value=2.0, value=float(cfg.llm_temperature), step=0.05)
        )
        llm_top_p = float(
            l2.slider("Top-p", min_value=0.0, max_value=1.0, value=float(cfg.llm_top_p), step=0.05)
        )
        llm_max_tokens = int(
            l3.number_input("Max Output Tokens", min_value=64, max_value=4096, value=int(cfg.llm_max_tokens), step=64)
        )
        l4, l5 = st.columns(2)
        llm_num_ctx = int(
            l4.number_input("Context Length (num_ctx)", min_value=512, max_value=8192, value=int(cfg.llm_num_ctx), step=256)
        )
        llm_timeout_seconds = int(
            l5.number_input("Timeout (seconds)", min_value=10, max_value=600, value=int(cfg.llm_timeout_seconds), step=10)
        )

    with tab_embed:
        st.caption("Changing the embedding model requires backend reinitialization and re-indexing existing documents.")
        embedding_model = st.text_input("Embedding Model", value=cfg.embedding_model)
        embedding_batch_size = int(
            st.number_input("Embedding Batch Size", min_value=1, max_value=128, value=int(cfg.embedding_batch_size))
        )

    with tab_chunk:
        st.caption("Updated chunking parameters apply to newly uploaded or re-indexed documents.")
        chunk_strategies = ["fixed", "recursive", "structure_aware"]
        chunking_strategy = st.selectbox(
            "Chunking Strategy",
            chunk_strategies,
            index=chunk_strategies.index(cfg.chunking_strategy),
        )
        c1, c2 = st.columns(2)
        chunk_size = int(
            c1.number_input("Chunk Size (chars)", min_value=100, max_value=4000, value=int(cfg.chunk_size), step=50)
        )
        chunk_overlap = int(
            c2.number_input("Chunk Overlap (chars)", min_value=0, max_value=1000, value=int(cfg.chunk_overlap), step=10)
        )

    with tab_ret:
        ret_strategies = ["vector", "bm25", "hybrid", "hybrid_rerank"]
        retrieval_strategy = st.selectbox(
            "Default Retrieval Strategy",
            ret_strategies,
            index=ret_strategies.index(cfg.retrieval_strategy),
        )
        r1, r2, r3 = st.columns(3)
        top_k = int(r1.number_input("Top-K", min_value=1, max_value=30, value=int(cfg.top_k)))
        similarity_threshold = float(
            r2.slider("Similarity Threshold", min_value=0.0, max_value=1.0, value=float(cfg.similarity_threshold), step=0.05)
        )
        rrf_k = int(r3.number_input("RRF Constant (k)", min_value=1, max_value=200, value=int(cfg.rrf_k)))

        r4, r5 = st.columns(2)
        mmr_lambda = float(
            r4.slider("MMR Lambda", min_value=0.0, max_value=1.0, value=float(cfg.mmr_lambda), step=0.05)
        )
        reranker_enabled = r5.checkbox(
            "Enable Cross-Encoder Reranking (uses extra RAM)",
            value=bool(cfg.reranker_enabled),
        )

    with tab_rel:
        enable_reliability_checks = st.checkbox(
            "Enable Post-Generation Reliability & Citation Verification",
            value=bool(cfg.enable_reliability_checks),
        )
        enable_self_correction = st.checkbox(
            "Enable Single-Retry Self-Correction on Flagged Answers",
            value=bool(cfg.enable_self_correction),
        )
        use_semantic_grounding = st.checkbox(
            "Enable Semantic Grounding Similarity Check",
            value=bool(cfg.use_semantic_grounding),
        )
        use_llm_verifier = st.checkbox(
            "Enable Optional Ollama Claim Verifier (adds extra LLM latency)",
            value=bool(cfg.use_llm_verifier),
        )

    save_clicked = st.form_submit_button("Validate & Save Settings", type="primary")

if save_clicked:
    try:
        updated_dict = cfg.model_dump(mode="python")
        updated_dict.update(
            {
                "ollama_base_url": ollama_base_url.strip(),
                "ollama_model": ollama_model.strip(),
                "llm_temperature": llm_temperature,
                "llm_top_p": llm_top_p,
                "llm_max_tokens": llm_max_tokens,
                "llm_num_ctx": llm_num_ctx,
                "llm_timeout_seconds": llm_timeout_seconds,
                "embedding_model": embedding_model.strip(),
                "embedding_batch_size": embedding_batch_size,
                "chunking_strategy": chunking_strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "retrieval_strategy": retrieval_strategy,
                "top_k": top_k,
                "similarity_threshold": similarity_threshold,
                "rrf_k": rrf_k,
                "mmr_lambda": mmr_lambda,
                "reranker_enabled": reranker_enabled,
                "enable_reliability_checks": enable_reliability_checks,
                "enable_self_correction": enable_self_correction,
                "use_semantic_grounding": use_semantic_grounding,
                "use_llm_verifier": use_llm_verifier,
            }
        )
        validated = AppConfig.model_validate(updated_dict)
        needs_reinit, msg = apply_runtime_settings(services, validated)
        if needs_reinit:
            st.session_state["settings_reinit_warning"] = msg
            st.warning(msg)
        else:
            st.session_state["settings_reinit_warning"] = None
            st.success(msg)
    except ValidationError as err:
        st.error(f"Invalid configuration: {err}")

st.divider()
if st.button("Reset to Default Settings"):
    defaults = AppConfig()
    defaults.ensure_directories()
    apply_runtime_settings(services, defaults)
    st.session_state["settings_reinit_warning"] = None
    st.success("Restored default settings and saved to disk.")
    st.rerun()
