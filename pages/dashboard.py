"""Page 1: System Dashboard displaying live operational metrics and Plotly charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.services.dashboard_service import get_dashboard_snapshot
from src.services.ui_state import (
    PLOTLY_DARK_LAYOUT,
    get_services,
    inject_custom_css,
    render_page_header,
)

inject_custom_css()
render_page_header(
    "Dashboard",
    "Real-time indexing status, query telemetry, latency analytics, and service health.",
)

services = get_services()

col_refresh, _ = st.columns([1, 5])
with col_refresh:
    if st.button("Refresh Status", width='stretch'):
        st.rerun()

snapshot = get_dashboard_snapshot(services, check_ollama=True)

# Top KPI rows
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Documents", snapshot["total_documents"])
m2.metric("Indexed Documents", snapshot["indexed_documents"])
m3.metric("Failed Documents", snapshot["failed_documents"])
m4.metric("Total Indexed Chunks", snapshot["total_chunks"])

q1, q2, q3, q4 = st.columns(4)
q1.metric("Total Questions Asked", snapshot["total_questions"])
q2.metric(
    "Avg Retrieval Latency",
    f"{snapshot['avg_retrieval_latency_ms']} ms"
    if snapshot["avg_retrieval_latency_ms"] is not None
    else "â€”",
)
q3.metric(
    "Avg Generation Latency",
    f"{snapshot['avg_generation_latency_ms']} ms"
    if snapshot["avg_generation_latency_ms"] is not None
    else "â€”",
)
q4.metric(
    "Avg Verification Latency",
    f"{snapshot['avg_verification_latency_ms']} ms"
    if snapshot["avg_verification_latency_ms"] is not None
    else "â€”",
)

st.divider()

# F, G, H: Service Health Row
st.subheader("System & Service Health")
h1, h2, h3 = st.columns(3)

ollama_health = snapshot["ollama_health"]
with h1:
    st.markdown('<div class="rag-card">', unsafe_allow_html=True)
    st.markdown("**Ollama Local LLM**")
    if ollama_health and ollama_health.available and ollama_health.target_model_available:
        st.success(f"Online â€” `{ollama_health.target_model}` ready")
    elif ollama_health and ollama_health.available:
        st.warning(ollama_health.message)
    else:
        st.error(ollama_health.message if ollama_health else "Health check unavailable.")
    st.markdown("</div>", unsafe_allow_html=True)

with h2:
    st.markdown('<div class="rag-card">', unsafe_allow_html=True)
    st.markdown("**Embedding & Reranker Status**")
    embed_state = "Loaded in memory" if snapshot["embedding_loaded"] else "Lazy standby (not yet loaded)"
    rerank_state = (
        "Enabled (Loaded)"
        if snapshot["reranker_loaded"]
        else ("Enabled (Standby)" if snapshot["reranker_enabled"] else "Disabled (8 GB RAM safe)")
    )
    st.info(f"Embedder: `{snapshot['embedding_model']}` ({embed_state})")
    st.caption(f"Cross-Encoder Reranker: {rerank_state}")
    st.markdown("</div>", unsafe_allow_html=True)

with h3:
    st.markdown('<div class="rag-card">', unsafe_allow_html=True)
    st.markdown("**ChromaDB & Process Memory**")
    st.success(f"Connected â€” Collection `{snapshot['chroma_collection']}` ({snapshot['total_chunks']} chunks)")
    st.caption(f"Python Process RSS: {snapshot['process_memory_mb']} MB")
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# A, B, C: Plotly Visualizations from real operational data
chart_left, chart_right = st.columns(2)

with chart_left:
    st.subheader("Document Statistics")
    if snapshot["total_documents"] == 0:
        st.info("No documents uploaded yet. Upload PDF, DOCX, or TXT files in Document Management.")
    else:
        doc_df = pd.DataFrame(
            [{"Format": k, "Count": v} for k, v in snapshot["doc_type_counts"].items()]
        )
        fig_docs = px.bar(
            doc_df,
            x="Format",
            y="Count",
            color="Format",
            title="Uploaded Documents by Format",
            color_discrete_sequence=["#38BDF8", "#34D399", "#A78BFA"],
        )
        fig_docs.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False)
        st.plotly_chart(fig_docs, width='stretch')

with chart_right:
    st.subheader("Retrieval Strategy Distribution")
    if not snapshot["strategy_counts"]:
        st.info("No questions recorded yet. Ask a question in AI Chat Assistant to populate analytics.")
    else:
        strat_df = pd.DataFrame(
            [{"Strategy": k, "Queries": v} for k, v in snapshot["strategy_counts"].items()]
        )
        fig_strat = px.pie(
            strat_df,
            names="Strategy",
            values="Queries",
            hole=0.45,
            title="Queries by Retrieval Strategy",
            color_discrete_sequence=["#38BDF8", "#34D399", "#FBBF24", "#FB923C", "#A78BFA"],
        )
        fig_strat.update_layout(**PLOTLY_DARK_LAYOUT)
        st.plotly_chart(fig_strat, width='stretch')

st.subheader("Query Latency & Activity History")
all_queries = snapshot["all_queries"]
if not all_queries:
    st.info("Query latency timeline will appear here after your first question.")
else:
    q_df = pd.DataFrame(all_queries)
    q_df["Query #"] = range(1, len(q_df) + 1)
    fig_lat = go.Figure()
    fig_lat.add_trace(
        go.Scatter(
            x=q_df["Query #"],
            y=q_df["retrieval_latency_ms"],
            mode="lines+markers",
            name="Retrieval (ms)",
            line={"color": "#38BDF8", "width": 2},
        )
    )
    fig_lat.add_trace(
        go.Scatter(
            x=q_df["Query #"],
            y=q_df["generation_latency_ms"],
            mode="lines+markers",
            name="Generation (ms)",
            line={"color": "#34D399", "width": 2},
        )
    )
    fig_lat.add_trace(
        go.Scatter(
            x=q_df["Query #"],
            y=q_df["verification_latency_ms"],
            mode="lines+markers",
            name="Verification (ms)",
            line={"color": "#FBBF24", "width": 2},
        )
    )
    fig_lat.update_layout(**PLOTLY_DARK_LAYOUT, title="Latency Breakdown per Question (ms)")
    st.plotly_chart(fig_lat, width='stretch')

st.divider()

# D, E: Recent Documents and Recent Queries
recent_left, recent_right = st.columns(2)
with recent_left:
    st.subheader("Recent Document Uploads")
    if not snapshot["recent_documents"]:
        st.caption("No documents indexed yet.")
    else:
        rows = [
            {
                "Document": d.doc_name,
                "Type": d.file_type.upper(),
                "Status": d.status,
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "Indexed At": d.indexed_at,
            }
            for d in snapshot["recent_documents"]
        ]
        st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

with recent_right:
    st.subheader("Recent Queries")
    if not snapshot["recent_queries"]:
        st.caption("No questions asked yet.")
    else:
        q_rows = [
            {
                "Question": q["question"][:60] + ("..." if len(q["question"]) > 60 else ""),
                "Strategy": q.get("strategy", ""),
                "Faithfulness": q.get("answer_faithfulness", ""),
                "Retrieval (ms)": q.get("retrieval_latency_ms", 0),
                "Gen (ms)": q.get("generation_latency_ms", 0),
            }
            for q in snapshot["recent_queries"]
        ]
        st.dataframe(pd.DataFrame(q_rows), width='stretch', hide_index=True)
