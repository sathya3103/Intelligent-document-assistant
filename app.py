"""Streamlit entry point for the Intelligent Document Assistant."""

from __future__ import annotations

import streamlit as st

from src.services.ui_state import get_services, inject_custom_css

st.set_page_config(
    page_title="INTELLIGENT DOCUMENT ASSISTANT",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
services = get_services()

with st.sidebar:
    st.markdown("### INTELLIGENT DOCUMENT ASSISTANT")
    st.caption("Advanced Retrieval-Augmented Generation Platform")
    st.divider()

pages = [
    st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
    st.Page("pages/documents.py", title="Document Management", icon="📁"),
    st.Page("pages/chat.py", title="AI Chat Assistant", icon="💬"),
    st.Page("pages/retrieval_explorer.py", title="Retrieval Explorer", icon="🔎"),
    st.Page("pages/evaluation.py", title="Evaluation Dashboard", icon="📈"),
    st.Page("pages/settings.py", title="Settings", icon="⚙️"),
]

navigation = st.navigation(pages)

with st.sidebar:
    st.caption("System Overview")
    stats = services.registry.get_stats()
    st.text(f"Indexed Docs : {stats['indexed_docs']}")
    st.text(f"Chroma Chunks: {services.chroma_manager.count_chunks()}")
    st.text(f"Strategy     : {services.config.retrieval_strategy}")
    st.text(f"LLM Model    : {services.config.ollama_model}")
    st.text(f"Embedder RAM : {'Loaded' if services.embedding_engine.is_loaded else 'Lazy (Standby)'}")

navigation.run()
