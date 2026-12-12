"""Page 3: AI Chat Assistant with grounded answers, citations, and reliability states."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.retrieval.hybrid_retriever import RetrievalStrategy
from src.services.ui_state import (
    faithfulness_badge_html,
    get_services,
    inject_custom_css,
    render_page_header,
)

inject_custom_css()
render_page_header(
    "AI Chat Assistant",
    "Ask natural-language questions grounded in your uploaded documents with verified source citations.",
)

services = get_services()

# Initialize persisted conversation state safely across reruns
if "chat_messages" not in st.session_state or "conversation_id" not in st.session_state:
    persisted = services.chat_store.load_state()
    st.session_state["conversation_id"] = persisted["conversation_id"]
    st.session_state["chat_messages"] = persisted["messages"]

STRATEGY_OPTIONS: dict[str, tuple[RetrievalStrategy, bool]] = {
    "Hybrid (Vector + BM25 + RRF)": ("hybrid", False),
    "Vector-only": ("vector", False),
    "BM25-only": ("bm25", False),
    "Hybrid + MMR": ("hybrid", True),
    "Hybrid + Reranking": ("hybrid_rerank", False),
}

# Controls bar & Ollama health status
ctrl_a, ctrl_b, ctrl_c, ctrl_d = st.columns([2.2, 2.0, 1.0, 1.0])
selected_mode = ctrl_a.selectbox(
    "Retrieval Strategy",
    list(STRATEGY_OPTIONS.keys()),
    index=0,
    key="chat_strategy_mode",
)
indexed_docs = services.registry.list_documents(status="indexed")
doc_filter_map = {f"{d.doc_name} ({d.doc_id[:12]})": d.doc_id for d in indexed_docs}
selected_doc_labels = ctrl_b.multiselect(
    "Filter Documents (optional)",
    list(doc_filter_map.keys()),
    default=[],
    key="chat_doc_filter",
)
selected_doc_ids = [doc_filter_map[lbl] for lbl in selected_doc_labels] or None

if ctrl_c.button("New Conversation", width='stretch'):
    fresh = services.chat_store.clear_conversation()
    st.session_state["conversation_id"] = fresh["conversation_id"]
    st.session_state["chat_messages"] = []
    st.rerun()

if ctrl_d.button("Clear Chat", width='stretch'):
    st.session_state["chat_messages"] = []
    services.chat_store.save_messages(st.session_state["conversation_id"], [])
    st.rerun()

health = services.llm_engine.check_health(timeout=2.0)
if health.available and health.target_model_available:
    st.caption(
        f"Ollama Online: `{health.target_model}` | Top-K: `{services.config.top_k}` | "
        f"Strategy: `{selected_mode}` | Reliability Checks: "
        f"`{'On' if services.config.enable_reliability_checks else 'Off'}`"
    )
elif health.available:
    st.warning(health.message)
else:
    st.error(
        f"Ollama Unavailable: {health.message} Retrieval and evidence gates remain active, "
        "but answer generation requires a running Ollama server."
    )

if selected_mode == "Hybrid + Reranking" and not services.config.reranker_enabled:
    st.info(
        "Cross-encoder reranking is currently disabled in Settings (8 GB RAM optimization). "
        "Hybrid + Reranking will safely fall back to Hybrid RRF unless enabled in Settings."
    )

if services.chroma_manager.count_chunks() == 0:
    st.info("No indexed chunks found. Upload documents on the **Document Management** page first.")


def _render_assistant_message(msg: dict[str, Any]) -> None:
    reliability = msg.get("reliability") or {}
    insufficient = bool(msg.get("insufficient_evidence"))
    abstained = bool(msg.get("abstained"))

    if abstained or insufficient:
        primary_label = "Insufficient evidence" if insufficient and not abstained else "Unsupported"
    else:
        primary_label = reliability.get("answer_faithfulness") or "Verified"

    st.markdown(faithfulness_badge_html(primary_label), unsafe_allow_html=True)

    if msg.get("ollama_available") is False or msg.get("error_message"):
        st.error(msg.get("error_message") or "Ollama service error.")

    if primary_label == "Contradictory" or reliability.get("has_contradictions"):
        st.warning(
            reliability.get("contradiction_summary")
            or "Conflicting information detected across retrieved sources."
        )
    elif primary_label == "Partially supported":
        st.warning("Partially supported answer â€” inspect verification details and citations below.")
    elif primary_label in ("Unsupported", "Insufficient evidence"):
        st.info("Safe handling active: unsupported claims were withheld or flagged.")

    st.markdown(msg.get("content", ""))

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.caption(f"Retrieval: **{msg.get('retrieval_latency_ms', 0)} ms**")
    c2.caption(f"Generation: **{msg.get('generation_latency_ms', 0)} ms**")
    c3.caption(f"Verification: **{msg.get('verification_latency_ms', 0)} ms**")
    c4.caption(f"Evidence: **{msg.get('evidence_strength', 'n/a')}**")

    if reliability:
        with st.expander("Reliability & Grounding Assessment", expanded=False):
            r1, r2, r3 = st.columns(3)
            r1.write(f"**Retrieval Evidence:** {reliability.get('retrieval_evidence_strength', 'n/a')}")
            r2.write(
                f"**Citation Validity:** "
                f"{'Valid' if reliability.get('citation_valid') else 'Issues detected'} "
                f"(Coverage: {reliability.get('citation_coverage', 0.0):.2f})"
            )
            r3.write(f"**Answer Faithfulness:** {reliability.get('answer_faithfulness', 'n/a')}")

            claims = reliability.get("claim_support") or {}
            st.caption(
                f"Claims ({claims.get('total_claims', 0)} total): "
                f"Supported={claims.get('supported', 0)}, "
                f"Partial={claims.get('partially_supported', 0)}, "
                f"Unsupported={claims.get('unsupported', 0)}, "
                f"Contradictory={claims.get('contradictory', 0)}"
            )
            if msg.get("fabricated_citations_detected"):
                st.error(
                    "Invalid / unretrieved citations flagged: "
                    + ", ".join(msg["fabricated_citations_detected"])
                )
            for cf in reliability.get("conflicts") or []:
                st.warning(
                    f"**Conflict:** {cf['description']}\n\n"
                    f"- *{cf['doc_a_name']} p.{cf['page_a']}*: {cf['passage_a']}\n"
                    f"- *{cf['doc_b_name']} p.{cf['page_b']}*: {cf['passage_b']}"
                )
            st.caption(reliability.get("score_methodology_note", ""))

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"Source Citations & Excerpts ({len(citations)})", expanded=False):
            for idx, cit in enumerate(citations, start=1):
                tag = "Cited inline" if cit.get("cited_in_text") else "Supporting passage"
                st.markdown(
                    f"**{idx}. [{cit['doc_name']}, p. {cit['page_number']}]** "
                    f"(`{cit['chunk_id']}` | {tag} | score={cit.get('score', 0):.4f})"
                )
                if cit.get("section_heading"):
                    st.caption(f"Section: {cit['section_heading']}")
                if cit.get("page_numbering_note"):
                    st.caption(f"Pagination note: {cit['page_numbering_note']}")
                st.code(cit.get("excerpt", ""), language=None)


# Render chat history
for message in st.session_state["chat_messages"]:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            _render_assistant_message(message)

# User input
prompt = st.chat_input("Ask a question about your uploaded documents...")
if prompt:
    user_entry = {"role": "user", "content": prompt}
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["chat_messages"]
    ]
    st.session_state["chat_messages"].append(user_entry)

    with st.chat_message("user"):
        st.markdown(prompt)

    strategy, use_mmr = STRATEGY_OPTIONS[selected_mode]
    with st.chat_message("assistant"):
        with st.spinner(f"Retrieving via {selected_mode} and generating grounded answer..."):
            result = services.answer_generator.generate_answer(
                question=prompt,
                chat_history=prior_history,
                strategy=strategy,
                doc_ids=selected_doc_ids,
                use_mmr=use_mmr,
            )
            serialized = services.chat_store.serialize_generated_answer(result)
            services.chat_store.record_query_result(result)

        _render_assistant_message(serialized)

    st.session_state["chat_messages"].append(serialized)
    services.chat_store.save_messages(
        st.session_state["conversation_id"],
        st.session_state["chat_messages"],
    )
