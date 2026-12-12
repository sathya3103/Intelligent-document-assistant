"""Page 2: Document Management (upload, deduplication, inspection, re-indexing, deletion)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.services.ui_state import get_services, inject_custom_css, render_page_header
from src.utils.helpers import compute_sha256_bytes

inject_custom_css()
render_page_header(
    "Document Management",
    "Upload PDF, DOCX, and TXT files, inspect metadata, search, re-index, or safely delete documents.",
)

services = get_services()

if "processed_upload_tokens" not in st.session_state:
    st.session_state["processed_upload_tokens"] = set()
if "last_upload_results" not in st.session_state:
    st.session_state["last_upload_results"] = []
if "pending_delete_doc_id" not in st.session_state:
    st.session_state["pending_delete_doc_id"] = None

# Upload Section
st.subheader("Upload & Index Documents")
uploaded_files = st.file_uploader(
    "Select one or more documents (.pdf, .docx, .txt)",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    key="doc_uploader",
)

if uploaded_files:
    new_files = []
    for uf in uploaded_files:
        file_bytes = uf.getvalue()
        token = f"{uf.name}:{compute_sha256_bytes(file_bytes)}"
        if token not in st.session_state["processed_upload_tokens"]:
            new_files.append((uf, file_bytes, token))

    if new_files:
        progress = st.progress(0, text="Starting document ingestion...")
        batch_outcomes = []
        total = len(new_files)

        for idx, (uf, file_bytes, token) in enumerate(new_files, start=1):
            progress.progress(
                int(((idx - 1) / total) * 100),
                text=f"Processing {uf.name} ({idx}/{total})...",
            )
            saved_path = services.ingestion_pipeline.save_uploaded_bytes(uf.name, file_bytes)
            result = services.ingestion_pipeline.ingest_file(saved_path, doc_name=uf.name)
            st.session_state["processed_upload_tokens"].add(token)
            batch_outcomes.append(
                {
                    "filename": uf.name,
                    "status": result.status,
                    "doc_id": result.doc_id,
                    "pages": result.page_count,
                    "chunks": result.chunk_count,
                    "message": result.message,
                }
            )

        progress.progress(100, text="Ingestion batch complete.")
        services.hybrid_retriever.refresh_lexical_index()
        st.session_state["last_upload_results"] = batch_outcomes

if st.session_state["last_upload_results"]:
    for item in st.session_state["last_upload_results"]:
        if item["status"] == "indexed":
            st.success(f"**{item['filename']}**: {item['message']}")
        elif item["status"] == "duplicate":
            st.warning(f"**{item['filename']}**: {item['message']}")
        else:
            st.error(f"**{item['filename']}**: {item['message']}")

st.divider()

# Document Inventory, Search & Filters
st.subheader("Indexed & Processed Documents")
f1, f2, f3 = st.columns([2, 1, 1])
search_query = f1.text_input("Search by filename or format", placeholder="e.g. policy, pdf...")
type_filter = f2.selectbox("Document Type", ["All", "PDF", "DOCX", "TXT"])
status_filter = f3.selectbox("Processing Status", ["All", "indexed", "failed"])

docs = services.registry.list_documents(
    status=None if status_filter == "All" else status_filter,
    search_query=search_query or None,
)
if type_filter != "All":
    docs = [d for d in docs if d.file_type.upper() == type_filter]

stats = services.registry.get_stats()
c1, c2, c3 = st.columns(3)
c1.metric("Active Indexed Docs", stats["indexed_docs"])
c2.metric("Failed Uploads", stats["failed_docs"])
c3.metric("Total Chunks in ChromaDB", services.chroma_manager.count_chunks())

if not docs:
    st.info("No documents match the current filters. Upload files above to populate the knowledge base.")
else:
    table_rows = [
        {
            "Doc ID": d.doc_id,
            "Document Name": d.doc_name,
            "Type": d.file_type.upper(),
            "Status": d.status,
            "Pages": d.page_count,
            "Chunks": d.chunk_count,
            "Size (KB)": round(d.size_bytes / 1024, 2),
            "Strategy": d.chunking_strategy,
            "Indexed At": d.indexed_at,
            "Error": d.error_message or "â€”",
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(table_rows), width='stretch', hide_index=True)

    st.divider()
    st.subheader("Inspect, Re-index, or Delete Document")
    doc_options = {f"{d.doc_name} ({d.doc_id}) [{d.status}]": d for d in docs}
    selected_label = st.selectbox("Select document", list(doc_options.keys()))
    selected_doc = doc_options[selected_label]

    meta_col, action_col = st.columns([2, 1])
    with meta_col:
        st.markdown("**Document Metadata**")
        if selected_doc.metadata.get("page_numbering_mode") == "logical_docx_breaks":
            st.info(selected_doc.metadata.get("page_numbering_note", "DOCX logical page breaks."))
        if selected_doc.error_message:
            st.error(f"Processing Error: {selected_doc.error_message}")
        st.json(
            {
                "doc_id": selected_doc.doc_id,
                "doc_name": selected_doc.doc_name,
                "file_hash_sha256": selected_doc.file_hash,
                "file_type": selected_doc.file_type,
                "size_bytes": selected_doc.size_bytes,
                "page_count": selected_doc.page_count,
                "chunk_count": selected_doc.chunk_count,
                "chunking": {
                    "strategy": selected_doc.chunking_strategy,
                    "chunk_size": selected_doc.chunk_size,
                    "chunk_overlap": selected_doc.chunk_overlap,
                },
                "indexed_at": selected_doc.indexed_at,
                "metadata": selected_doc.metadata,
            }
        )

    with action_col:
        st.markdown("**Actions**")
        st.caption(
            f"Re-index uses active settings: `{services.config.chunking_strategy}`, "
            f"size={services.config.chunk_size}, overlap={services.config.chunk_overlap}."
        )
        if st.button(
            "Re-index Document",
            disabled=(selected_doc.status != "indexed"),
            width='stretch',
        ):
            try:
                with st.spinner(f"Re-indexing {selected_doc.doc_name}..."):
                    re_res = services.ingestion_pipeline.reindex_document(selected_doc.doc_id)
                    services.hybrid_retriever.refresh_lexical_index()
                st.success(re_res.message)
                st.rerun()
            except Exception as err:
                st.error(f"Re-indexing failed: {err}")

        st.markdown("---")
        if st.button("Delete Document", type="secondary", width='stretch'):
            st.session_state["pending_delete_doc_id"] = selected_doc.doc_id

        if st.session_state["pending_delete_doc_id"] == selected_doc.doc_id:
            st.warning(
                f"Confirm permanent deletion of **{selected_doc.doc_name}** "
                f"(`{selected_doc.doc_id}`) from ChromaDB and Registry?"
            )
            conf_a, conf_b = st.columns(2)
            if conf_a.button("Confirm Delete", type="primary", width='stretch'):
                services.ingestion_pipeline.delete_document(
                    selected_doc.doc_id,
                    delete_source_file=True,
                )
                services.hybrid_retriever.refresh_lexical_index()
                st.session_state["pending_delete_doc_id"] = None
                st.success(f"Deleted '{selected_doc.doc_name}'.")
                st.rerun()
            if conf_b.button("Cancel", width='stretch'):
                st.session_state["pending_delete_doc_id"] = None
                st.rerun()
