"""
app_pages/styles.py
===================
British Airways-inspired executive analytics styling, color palette,
and reusable UI card components.
"""

from __future__ import annotations

import html
import streamlit as st

BA_NAVY = "#01295C"
BA_BLUE = "#075AAA"
BA_RED = "#EB2226"
BA_SLATE = "#475569"
BA_BG = "#F8FAFC"
BA_GREEN = "#15803D"
BA_AMBER = "#B45309"

SATISFACTION_COLORS = {
    "Satisfied": "#15803D",
    "Neutral": "#D97706",
    "Dissatisfied": "#DC2626",
}

SENTIMENT_COLORS = {
    "positive": "#15803D",
    "neutral": "#D97706",
    "negative": "#DC2626",
}


def inject_global_styles() -> None:
    """Inject clean corporate airline analytics CSS."""
    st.markdown(
        f"""
        <style>
        /* Main container & typography */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}
        h1, h2, h3 {{
            color: {BA_NAVY};
            letter-spacing: -0.01em;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {BA_NAVY};
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}
        section[data-testid="stSidebar"] * {{
            color: #F1F5F9;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            padding: 0.35rem 0.5rem;
            border-radius: 6px;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: rgba(255, 255, 255, 0.16);
        }}

        /* Top banner */
        .ba-header-banner {{
            background: linear-gradient(135deg, {BA_NAVY} 0%, {BA_BLUE} 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 12px;
            border-bottom: 4px solid {BA_RED};
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(1, 41, 92, 0.12);
        }}
        .ba-header-banner h1 {{
            color: #FFFFFF !important;
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
        }}
        .ba-header-banner p {{
            color: #E2E8F0;
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
        }}

        /* KPI Metric Cards */
        .ba-kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid {BA_BLUE};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
            height: 100%;
        }}
        .ba-kpi-card.accent-red {{
            border-top-color: {BA_RED};
        }}
        .ba-kpi-card.accent-green {{
            border-top-color: {BA_GREEN};
        }}
        .ba-kpi-card.accent-amber {{
            border-top-color: {BA_AMBER};
        }}
        .ba-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }}
        .ba-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {BA_NAVY};
            line-height: 1.2;
        }}
        .ba-kpi-sub {{
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.3rem;
        }}

        /* General info/result cards */
        .ba-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
        }}
        .ba-card-title {{
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {BA_BLUE};
            margin-bottom: 0.4rem;
        }}
        .ba-badge {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            color: #FFFFFF;
        }}
        .ba-keyword-pill {{
            display: inline-block;
            background: #EFF6FF;
            color: {BA_NAVY};
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.18rem 0.55rem;
            font-size: 0.8rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            font-weight: 500;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ba-header-banner">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "blue") -> None:
    accent_cls = f"accent-{accent}" if accent in {"red", "green", "amber"} else ""
    sub_html = f'<div class="ba-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="ba-kpi-card {accent_cls}">
            <div class="ba-kpi-label">{html.escape(label)}</div>
            <div class="ba-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, color: str) -> str:
    return f'<span class="ba-badge" style="background-color:{color};">{html.escape(text)}</span>'
