"""Page 5: Evaluation Dashboard for comprehensive retrieval, generation, and reliability evaluation."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.retrieval.hybrid_retriever import RetrievalStrategy
from src.services.evaluation_service import (
    execute_evaluation_and_save,
    list_evaluation_reports,
)
from src.services.ui_state import (
    PLOTLY_DARK_LAYOUT,
    get_services,
    inject_custom_css,
    render_page_header,
)

inject_custom_css()
render_page_header(
    "Evaluation Dashboard",
    "Evidence-based evaluation across 37 curated cases: retrieval, generation, citations, abstention, and contradictions.",
)

services = get_services()

STRATEGY_CHOICES: dict[str, tuple[RetrievalStrategy, bool]] = {
    "Hybrid (RRF)": ("hybrid", False),
    "Vector-only": ("vector", False),
    "BM25-only": ("bm25", False),
    "Hybrid + MMR": ("hybrid", True),
    "Hybrid + Reranking": ("hybrid_rerank", False),
}


def _fmt_metric(value: Any, suffix: str = "") -> str:
    if value is None:
        return "Not evaluated"
    if isinstance(value, float):
        return f"{value:.4f}{suffix}" if not suffix else f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


# Evaluation Controls
st.subheader("Run Evaluation")
c1, c2, c3 = st.columns([2, 1, 1.5])
gen_strategy_label = c1.selectbox("Generation Retrieval Strategy", list(STRATEGY_CHOICES.keys()), index=0)
bench_top_k = int(c2.number_input("Top-K", min_value=1, max_value=10, value=3))
enable_reranker = c3.checkbox("Enable Cross-Encoder Reranking", value=False)

b1, b2, b3 = st.columns(3)
run_retrieval_only = b1.button("Run Retrieval Evaluation", width='stretch')
run_generation_only = b2.button("Run Generation Evaluation", width='stretch')
run_complete = b3.button("Run Complete Evaluation", type="primary", width='stretch')

if run_retrieval_only or run_generation_only or run_complete:
    strat, use_mmr = STRATEGY_CHOICES[gen_strategy_label]
    progress_bar = st.progress(0, text="Initializing evaluation...")

    def _on_progress(frac: float, msg: str) -> None:
        progress_bar.progress(max(0, min(100, int(frac * 100))), text=msg)

    try:
        saved_report = execute_evaluation_and_save(
            evaluation_dir=services.config.evaluation_dir,
            base_config=services.config,
            embedding_engine=services.embedding_engine,
            llm_engine=services.llm_engine,
            top_k=bench_top_k,
            generation_strategy=strat,
            use_mmr_for_generation=use_mmr,
            run_retrieval=(run_retrieval_only or run_complete),
            run_generation=(run_generation_only or run_complete),
            enable_reranker=enable_reranker,
            progress_callback=_on_progress,
        )
        progress_bar.progress(100, text="Evaluation saved.")
        st.success(
            f"Evaluation `{saved_report.get('run_id', saved_report['_filename'])}` "
            f"finished with status `{saved_report.get('execution_status', 'completed')}`."
        )
        st.rerun()
    except Exception as err:
        st.error(f"Evaluation failed: {err}")

st.divider()

reports = list_evaluation_reports(services.config.evaluation_dir)
if not reports:
    st.info(
        "No evaluation reports saved yet. Run **Retrieval Evaluation** (no Ollama required) or "
        "**Complete Evaluation** above to generate verified metrics and exportable reports."
    )
    st.stop()

report_labels = {
    f"{r.get('_filename')} ({r.get('created_at', 'unknown')}) [{r.get('execution_status', r.get('report_type', 'eval'))}]": r
    for r in reports
}
selected_label = st.selectbox("Evaluation History (Saved Runs)", list(report_labels.keys()))
report = report_labels[selected_label]

repro = report.get("reproducibility") or {}
st.caption(
    f"Scope: **{report.get('phase_scope', 'Evaluation')}** | "
    f"Status: **{report.get('execution_status', 'unknown')}** | "
    f"Questions: **{report.get('cases_count', len(report.get('cases', [])))}** | "
    f"Top-K: **{report.get('top_k', 'n/a')}** | "
    f"LLM: `{repro.get('llm_model', 'n/a')}`"
)

if report.get("interpretation"):
    st.info(f"**Summary Interpretation:** {report['interpretation']}")

# 1. Retrieval Strategy Comparison
strategies = report.get("strategies") or report.get("retrieval_comparison") or []
if strategies:
    st.subheader("Retrieval Strategy Comparison")
    strat_df = pd.DataFrame(strategies).rename(
        columns={
            "label": "Strategy",
            "status": "Status",
            "precision_at_k": "Precision@K",
            "recall_at_k": "Recall@K",
            "mrr": "MRR",
            "hit_rate_at_k": "Hit Rate@K",
            "context_relevance": "Context Relevance",
            "avg_latency_ms": "Mean Latency (ms)",
            "median_latency_ms": "Median Latency (ms)",
            "p95_latency_ms": "P95 Latency (ms)",
            "cases_evaluated": "Cases",
            "not_executed_reason": "Notes",
        }
    )
    st.dataframe(strat_df, width='stretch', hide_index=True)

    executed_df = strat_df[strat_df.get("Status", "executed") == "executed"] if "Status" in strat_df else strat_df
    if not executed_df.empty:
        c_left, c_right = st.columns(2)
        with c_left:
            metric_cols = [c for c in ["Precision@K", "Recall@K", "MRR", "Hit Rate@K", "Context Relevance"] if c in executed_df]
            melted = executed_df.melt(
                id_vars=["Strategy"],
                value_vars=metric_cols,
                var_name="Metric",
                value_name="Score",
            )
            fig_metrics = px.bar(
                melted,
                x="Strategy",
                y="Score",
                color="Metric",
                barmode="group",
                title="Retrieval Quality Comparison",
                color_discrete_sequence=["#38BDF8", "#34D399", "#FBBF24", "#A78BFA", "#F472B6"],
            )
            fig_metrics.update_layout(**PLOTLY_DARK_LAYOUT)
            st.plotly_chart(fig_metrics, width='stretch')

        with c_right:
            lat_col = "Mean Latency (ms)" if "Mean Latency (ms)" in executed_df else "Avg Latency (ms)"
            fig_lat = px.bar(
                executed_df,
                x="Strategy",
                y=lat_col,
                color="Strategy",
                title="Retrieval Latency Comparison (ms)",
                color_discrete_sequence=["#38BDF8", "#34D399", "#FBBF24", "#FB923C", "#A78BFA"],
            )
            fig_lat.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False)
            st.plotly_chart(fig_lat, width='stretch')

st.divider()

# 2. Generation, Citation, Abstention & Contradiction Metrics
st.subheader("Generation & Reliability Evaluation")
gen_metrics = report.get("generation_metrics")
rel_metrics = report.get("reliability_metrics") or {}
cite_metrics = report.get("citation_validation") or {}
abs_metrics = report.get("abstention_performance") or {}
con_metrics = report.get("contradiction_detection") or {}

if not gen_metrics:
    st.warning(
        "Generation metrics are **Not evaluated** for this run (either retrieval-only mode was selected "
        "or Ollama was unavailable). No generation scores are fabricated."
    )
else:
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Answer Correctness", _fmt_metric(gen_metrics.get("answer_correctness")))
    g2.metric("Faithfulness (Supported)", _fmt_metric(gen_metrics.get("faithfulness_supported_rate")))
    g3.metric("Answer Relevance", _fmt_metric(gen_metrics.get("answer_relevance")))
    g4.metric("Context Relevance", _fmt_metric(gen_metrics.get("context_relevance")))

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Citation Precision", _fmt_metric(cite_metrics.get("citation_precision")))
    r2.metric("Unsupported Claim Rate", _fmt_metric(rel_metrics.get("unsupported_claim_rate")))
    r3.metric("Abstention Rate", _fmt_metric(abs_metrics.get("abstention_rate")))
    r4.metric(
        "Contradictions Detected",
        f"{con_metrics.get('contradictions_detected', 0)} / {con_metrics.get('contradictions_in_corpus_cases', 0)}"
        if con_metrics
        else "N/A",
    )

    gen_lat = (gen_metrics.get("generation_latency_stats_ms") or {}).get("mean_ms")
    ret_lat = (gen_metrics.get("retrieval_latency_stats_ms") or {}).get("mean_ms")
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Mean Retrieval Latency", _fmt_metric(ret_lat, " ms"))
    l2.metric("Mean Generation Latency", _fmt_metric(gen_lat, " ms"))
    l3.metric("Unanswerable Abstention Acc", _fmt_metric(abs_metrics.get("unanswerable_abstention_accuracy")))
    l4.metric("Incorrect Abstentions", str(abs_metrics.get("incorrect_abstentions", "N/A")))

    # Generation / Citation / Abstention Plotly charts
    viz_1, viz_2 = st.columns(2)
    with viz_1:
        overview_rows = [
            {"Metric": "Answer Correctness", "Value": gen_metrics.get("answer_correctness") or 0.0},
            {"Metric": "Faithfulness", "Value": gen_metrics.get("faithfulness_supported_rate") or 0.0},
            {"Metric": "Answer Relevance", "Value": gen_metrics.get("answer_relevance") or 0.0},
            {"Metric": "Citation Precision", "Value": cite_metrics.get("citation_precision") or 0.0},
            {"Metric": "Citation Coverage", "Value": cite_metrics.get("avg_citation_coverage") or 0.0},
        ]
        fig_ov = px.bar(
            pd.DataFrame(overview_rows),
            x="Metric",
            y="Value",
            color="Metric",
            title="Generation & Citation Quality Overview",
            color_discrete_sequence=["#38BDF8", "#34D399", "#A78BFA", "#FBBF24", "#F472B6"],
        )
        fig_ov.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_ov, width='stretch')

    with viz_2:
        abs_rows = [
            {"Outcome": "Correct Abstentions", "Count": abs_metrics.get("correct_abstentions", 0)},
            {"Outcome": "Incorrect Abstentions", "Count": abs_metrics.get("incorrect_abstentions", 0)},
            {"Outcome": "Answered Unanswerable", "Count": abs_metrics.get("answered_unanswerable", 0)},
            {"Outcome": "Valid Citations", "Count": cite_metrics.get("valid_citations", 0)},
            {"Outcome": "Invalid Citations", "Count": cite_metrics.get("invalid_citations", 0)},
        ]
        fig_abs = px.bar(
            pd.DataFrame(abs_rows),
            x="Outcome",
            y="Count",
            color="Outcome",
            title="Abstention & Citation Audit Counts",
            color_discrete_sequence=["#34D399", "#FBBF24", "#EF4444", "#38BDF8", "#FB923C"],
        )
        fig_abs.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False)
        st.plotly_chart(fig_abs, width='stretch')

cat_breakdown = report.get("category_breakdown") or []
if cat_breakdown:
    cat_df = pd.DataFrame(cat_breakdown)
    st.subheader("Per-Category Performance")
    st.dataframe(cat_df, width='stretch', hide_index=True)
    if "avg_answer_correctness" in cat_df and cat_df["avg_answer_correctness"].notna().any():
        fig_cat = px.bar(
            cat_df.dropna(subset=["avg_answer_correctness"]),
            x="category",
            y="avg_answer_correctness",
            color="category",
            title="Answer Correctness by Question Category",
        )
        fig_cat.update_layout(**PLOTLY_DARK_LAYOUT, showlegend=False, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_cat, width='stretch')

st.divider()

# 3. Failed/Skipped Cases, Individual Test Case Inspector & Reproducibility
failed_skipped = report.get("failed_or_skipped_cases") or []
if failed_skipped:
    with st.expander(f"Failed or Skipped Cases ({len(failed_skipped)})", expanded=True):
        st.dataframe(pd.DataFrame(failed_skipped), width='stretch', hide_index=True)

cases = report.get("per_question_results") or report.get("cases") or []
if cases:
    st.subheader("Inspect Individual Test Case")
    case_map = {
        f"{c.get('test_id', c.get('case_id', idx))} [{c.get('category', 'general')}] â€” {str(c.get('question', c.get('query', '')))[:75]}": c
        for idx, c in enumerate(cases, start=1)
    }
    chosen_case = case_map[st.selectbox("Select test case", list(case_map.keys()))]
    st.write(f"**Question:** {chosen_case.get('question', chosen_case.get('query', ''))}")
    col_exp, col_gen = st.columns(2)
    with col_exp:
        st.markdown("**Expected Answer / Ground Truth**")
        st.info(chosen_case.get("expected_answer", chosen_case.get("expected_phrase", "N/A")))
        st.caption(f"Ground-Truth Chunk IDs: `{chosen_case.get('ground_truth_chunk_ids', chosen_case.get('matched_chunk_ids', []))}`")
    with col_gen:
        st.markdown("**Generated Answer & Reliability**")
        st.write(chosen_case.get("generated_answer") or "Not evaluated")
        st.caption(
            f"Status: `{chosen_case.get('status', 'n/a')}` | "
            f"Faithfulness: `{chosen_case.get('faithfulness_label', 'N/A')}` | "
            f"Correctness: `{chosen_case.get('answer_correctness', 'N/A')}` | "
            f"Relevance: `{chosen_case.get('answer_relevance', 'N/A')}`"
        )
    st.json(chosen_case)

with st.expander("Reproducibility Metadata & Limitations", expanded=False):
    if repro:
        st.json(repro)
    for lim in report.get("limitations") or []:
        st.caption(f"- {lim}")

st.subheader("Export Evaluation Report")
exp1, exp2, exp3 = st.columns(3)
exp1.download_button(
    "Download JSON Report",
    data=json.dumps(report, indent=2),
    file_name=report.get("_filename", "evaluation_report.json"),
    mime="application/json",
    width='stretch',
)
if strategies:
    exp2.download_button(
        "Download Retrieval CSV",
        data=pd.DataFrame(strategies).to_csv(index=False),
        file_name=report.get("_filename", "report").replace(".json", "_retrieval.csv"),
        mime="text/csv",
        width='stretch',
    )
if cases:
    exp3.download_button(
        "Download Per-Case CSV",
        data=pd.DataFrame(cases).to_csv(index=False),
        file_name=report.get("_filename", "report").replace(".json", "_cases.csv"),
        mime="text/csv",
        width='stretch',
    )
