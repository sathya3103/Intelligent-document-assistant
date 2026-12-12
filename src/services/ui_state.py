"""Shared Streamlit UI state, cached backend accessor, and dark-theme styling."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.services.app_service import BackendServices, build_backend_services

PLOTLY_DARK_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(17, 24, 39, 0.55)",
    "font": {"color": "#E2E8F0", "family": "Inter, Segoe UI, sans-serif", "size": 12},
    "margin": {"l": 24, "r": 24, "t": 42, "b": 24},
    "xaxis": {"gridcolor": "rgba(148, 163, 184, 0.14)", "zerolinecolor": "rgba(148, 163, 184, 0.2)"},
    "yaxis": {"gridcolor": "rgba(148, 163, 184, 0.14)", "zerolinecolor": "rgba(148, 163, 184, 0.2)"},
    "legend": {"bgcolor": "rgba(0,0,0,0)"},
}

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.82rem;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-size: 1.45rem;
        font-weight: 600;
    }
    .rag-header-box {
        background: #111827;
        border: 1px solid #1E293B;
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
    }
    .rag-header-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: 0.01em;
    }
    .rag-header-sub {
        font-size: 0.9rem;
        color: #94A3B8;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .rag-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        border: 1px solid transparent;
        margin-right: 0.4rem;
    }
    .badge-supported { background: rgba(16, 185, 129, 0.14); color: #34D399; border-color: rgba(16, 185, 129, 0.35); }
    .badge-partial { background: rgba(245, 158, 11, 0.14); color: #FBBF24; border-color: rgba(245, 158, 11, 0.35); }
    .badge-unsupported { background: rgba(239, 68, 68, 0.14); color: #F87171; border-color: rgba(239, 68, 68, 0.35); }
    .badge-contradictory { background: rgba(249, 115, 22, 0.14); color: #FB923C; border-color: rgba(249, 115, 22, 0.35); }
    .badge-neutral { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border-color: rgba(148, 163, 184, 0.35); }
    .badge-info { background: rgba(56, 189, 248, 0.14); color: #38BDF8; border-color: rgba(56, 189, 248, 0.35); }
    .rag-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
    }
</style>
"""


_SERVICES_OVERRIDE: BackendServices | None = None


def set_services_override(services: BackendServices | None) -> None:
    """Set or clear an in-process BackendServices override for isolated testing."""
    global _SERVICES_OVERRIDE
    _SERVICES_OVERRIDE = services


@st.cache_resource(show_spinner=False)
def get_cached_services() -> BackendServices:
    """Create and cache backend singletons once per Streamlit server process."""
    return build_backend_services()


def get_services() -> BackendServices:
    """Return active BackendServices without storing non-serializable objects in session_state."""
    if _SERVICES_OVERRIDE is not None:
        return _SERVICES_OVERRIDE
    return get_cached_services()


def inject_custom_css() -> None:
    """Apply dark SaaS styling selectively without overriding core Streamlit widgets."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent header card across pages."""
    st.markdown(
        f"""
        <div class="rag-header-box">
            <div class="rag-header-title">{title}</div>
            <div class="rag-header-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def faithfulness_badge_html(label: str) -> str:
    """Return styled HTML pill for reliability / faithfulness status."""
    normalized = (label or "").strip().lower()
    if normalized == "supported":
        cls = "badge-supported"
    elif normalized == "partially supported":
        cls = "badge-partial"
    elif normalized in ("unsupported", "insufficient evidence"):
        cls = "badge-unsupported"
    elif normalized == "contradictory":
        cls = "badge-contradictory"
    else:
        cls = "badge-neutral"
    return f'<span class="rag-badge {cls}">{label}</span>'
