"""Page 4: Retrieval Explorer for inspecting dense, BM25, RRF, MMR, and reranking internals."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.retrieval.hybrid_retriever import RetrievalStrategy
from src.services.ui_state import (
    PLOTLY_DARK_LAYOUT,
    get_services,
    inject_custom_css,
    render_page_header,
)

inject_custom_css()
render_page_header(
    "Retrieval Explorer",
    "Inspect ChromaDB cosine similarity vs. cosine distance, BM25 ranks, RRF fusion, MMR, and reranking.",
)

services = get_services()

if services.chroma_manager.count_chunks() == 0:
    st.info("No chunks indexed yet. Upload documents in **Document Management** to explore retrieval.")
    st.stop()

STRATEGY_MAP: dict[str, tuple[RetrievalStrategy, bool]] = {
    "Hybrid (RRF)": ("hybrid", False),
    "Vector-only": ("vector", False),
    "BM25-only": ("bm25", False),
    "Hybrid + MMR": ("hybrid", True),
    "Hybrid + Reranking": ("hybrid_rerank", False),
}

with st.form("retrieval_explorer_form"):
    query = st.text_input(
        "Enter retrieval query",
        placeholder="e.g. How does Reciprocal Rank Fusion combine vector and BM25?",
    )
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1.5])
    selected_label = c1.selectbox("Primary Strategy", list(STRATEGY_MAP.keys()))
    top_k = int(c2.number_input("Top-K", min_value=1, max_value=20, value=services.config.top_k))
    mmr_lambda = float(
        c3.slider("MMR Lambda", min_value=0.0, max_value=1.0, value=float(services.config.mmr_lambda), step=0.05)
    )
    compare_all = c4.checkbox("Compare all 5 strategies", value=True)
    submitted = st.form_submit_button("Run Retrieval Inspection", type="primary")

if submitted and query.strip():
    strategy, use_mmr = STRATEGY_MAP[selected_label]
    response = services.hybrid_retriever.retrieve(
        query=query.strip(),
        top_k=top_k,
        strategy=strategy,
        use_mmr=use_mmr,
        mmr_lambda=mmr_lambda,
    )

    st.subheader(f"Primary Results â€” {selected_label}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chunks Returned", len(response.results))
    m2.metric("Retrieval Latency", f"{response.latency_ms} ms")
    m3.metric("Reranker Active", "Yes" if response.reranker_used else "No")
    m4.metric("RRF Constant (k)", services.config.rrf_k)

    if response.reranker_fallback_reason and strategy == "hybrid_rerank":
        st.info(f"Reranker fallback notice: {response.reranker_fallback_reason}")

    st.caption(
        "Score definition: ChromaDB `cosine_distance = 1 - cos_sim` (lower is closer), "
        "while `cosine_similarity = max(0, min(1, 1 - cosine_distance))` (higher is closer)."
    )

    if not response.results:
        st.warning("No chunks matched this query.")
    else:
        rows = []
        for idx, chunk in enumerate(response.results, start=1):
            rows.append(
                {
                    "Final Rank": idx,
                    "Document": chunk.doc_name,
                    "Page": chunk.page_number,
                    "Chunk ID": chunk.chunk_id,
                    "Cosine Similarity": round(chunk.cosine_similarity, 4)
                    if chunk.cosine_similarity is not None
                    else None,
                    "Cosine Distance": round(chunk.cosine_distance, 4)
                    if chunk.cosine_distance is not None
                    else None,
                    "Dense Rank": chunk.vector_rank,
                    "BM25 Score": round(chunk.bm25_score, 4) if chunk.bm25_score is not None else None,
                    "BM25 Rank": chunk.bm25_rank,
                    "RRF Score": round(chunk.rrf_score, 6) if chunk.rrf_score is not None else None,
                    "MMR Score": round(chunk.mmr_score, 4) if chunk.mmr_score is not None else None,
                    "Rerank Score": round(chunk.rerank_score, 4)
                    if (response.reranker_used and chunk.rerank_score is not None)
                    else None,
                }
            )
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

        st.markdown("**Inspect Retrieved Passages**")
        for idx, chunk in enumerate(response.results, start=1):
            header = (
                f"#{idx} | {chunk.doc_name} (p. {chunk.page_number}) | "
                f"`{chunk.chunk_id}` | method={chunk.retrieval_method} | score={chunk.score:.4f}"
            )
            with st.expander(header, expanded=(idx <= 2)):
                st.write(
                    f"**Section:** {chunk.section_heading or 'â€”'} | "
                    f"**Cosine Similarity:** {chunk.cosine_similarity if chunk.cosine_similarity is not None else 'â€”'} | "
                    f"**Cosine Distance:** {chunk.cosine_distance if chunk.cosine_distance is not None else 'â€”'} | "
                    f"**BM25:** {round(chunk.bm25_score, 4) if chunk.bm25_score is not None else 'â€”'} | "
                    f"**RRF:** {round(chunk.rrf_score, 6) if chunk.rrf_score is not None else 'â€”'}"
                )
                st.code(chunk.text, language=None)

    if compare_all:
        st.divider()
        st.subheader("Side-by-Side Strategy Comparison")
        comp_rows = []
        for label, (strat, mmr_flag) in STRATEGY_MAP.items():
            comp_res = services.hybrid_retriever.retrieve(
                query=query.strip(),
                top_k=top_k,
                strategy=strat,
                use_mmr=mmr_flag,
                mmr_lambda=mmr_lambda,
            )
            top_hit = comp_res.results[0] if comp_res.results else None
            comp_rows.append(
                {
                    "Strategy": label,
                    "Chunks Returned": len(comp_res.results),
                    "Latency (ms)": comp_res.latency_ms,
                    "Top Document": top_hit.doc_name if top_hit else "â€”",
                    "Top Chunk ID": top_hit.chunk_id if top_hit else "â€”",
                    "Top Cosine Similarity": round(top_hit.cosine_similarity, 4)
                    if (top_hit and top_hit.cosine_similarity is not None)
                    else None,
                    "Top BM25 Score": round(top_hit.bm25_score, 4)
                    if (top_hit and top_hit.bm25_score is not None)
                    else None,
                    "Reranker Used": "Yes" if comp_res.reranker_used else "No",
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, width='stretch', hide_index=True)

        fig = px.bar(
            comp_df,
            x="Strategy",
            y="Latency (ms)",
            color="Strategy",
            title="Retrieval Latency Comparison (ms)",
            color_discrete_sequence=["#38BDF8", "#34D399", "#FBBF24", "#FB923C", "#A78BFA"],
        )
        fig.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False)
        st.plotly_chart(fig, width='stretch')
elif submitted:
    st.warning("Please enter a query before running retrieval inspection.")
