"""
app_pages/sentiment_page.py
===========================
Dedicated VADER Sentiment Analysis page with distribution charts,
compound score histogram, and most positive / negative reviews.
"""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import (
    BA_BLUE,
    BA_GREEN,
    BA_NAVY,
    BA_RED,
    SENTIMENT_COLORS,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame | None) -> None:
    render_page_header(
        "VADER Sentiment Analysis",
        "Lexicon-based sentiment polarity and compound score distribution across all British Airways customer reviews.",
    )

    if df is None or df.empty:
        st.error("Dataset not loaded. Place `british_airways_reviews.csv` or `processed_reviews.csv` in `data/`.")
        return

    pos_count = int((df["sentiment"] == "positive").sum())
    neu_count = int((df["sentiment"] == "neutral").sum())
    neg_count = int((df["sentiment"] == "negative").sum())
    mean_score = float(df["sentiment_score"].mean())
    median_score = float(df["sentiment_score"].median())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Positive Reviews", f"{pos_count:,}", f"{pos_count/len(df)*100:.1f}% (compound >= +0.05)", accent="green")
    with k2:
        render_kpi_card("Neutral Reviews", f"{neu_count:,}", f"{neu_count/len(df)*100:.1f}% (-0.05 to +0.05)", accent="amber")
    with k3:
        render_kpi_card("Negative Reviews", f"{neg_count:,}", f"{neg_count/len(df)*100:.1f}% (compound <= -0.05)", accent="red")
    with k4:
        render_kpi_card("Mean / Median Score", f"{mean_score:+.3f}", f"Median: {median_score:+.3f}", accent="blue")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        sent_counts = (
            df["sentiment"]
            .value_counts()
            .reindex(["positive", "neutral", "negative"], fill_value=0)
            .reset_index()
        )
        sent_counts.columns = ["Sentiment", "Count"]
        fig_bar = px.bar(
            sent_counts,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text="Count",
            title="Sentiment Category Counts (VADER)",
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(showlegend=False, height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        fig_hist = px.histogram(
            df,
            x="sentiment_score",
            nbins=40,
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            title="Compound Sentiment Score Distribution",
            labels={"sentiment_score": "VADER Compound Score"},
        )
        fig_hist.add_vline(x=0.05, line_dash="dash", line_color=BA_GREEN, annotation_text="+0.05")
        fig_hist.add_vline(x=-0.05, line_dash="dash", line_color=BA_RED, annotation_text="-0.05")
        fig_hist.update_layout(height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("### Overall Sentiment Insights")
    st.markdown(
        f"""
        <div class="ba-card">
            <div class="ba-card-title">VADER Polarity Summary</div>
            Out of <b>{len(df):,}</b> reviews, <b>{pos_count:,} ({pos_count/len(df)*100:.1f}%)</b> are scored positive and
            <b>{neg_count:,} ({neg_count/len(df)*100:.1f}%)</b> are scored negative, leaving only
            <b>{neu_count:,} ({neu_count/len(df)*100:.1f}%)</b> neutral. This bimodal U-shaped distribution is typical
            of airline review platforms where passengers with strongly positive or strongly negative experiences are most
            motivated to post feedback.
        </div>
        """,
        unsafe_allow_html=True,
    )

    top_n = st.slider("Number of extreme reviews to inspect", min_value=3, max_value=15, value=5)
    col_pos, col_neg = st.columns(2)

    with col_pos:
        st.markdown("#### Most Positive Reviews")
        top_pos = df.nlargest(top_n, "sentiment_score")
        for _, row in top_pos.iterrows():
            title_txt = html.escape(str(row["title"])) if str(row["title"]).strip() else "Untitled Review"
            body_txt = html.escape(str(row["reviews"])[:360]) + ("..." if len(str(row["reviews"])) > 360 else "")
            st.markdown(
                f"""
                <div class="ba-card" style="border-left:4px solid {BA_GREEN};">
                    <div style="font-weight:700;color:{BA_NAVY};">{title_txt}
                        <span style="float:right;color:{BA_GREEN};">Score: {row['sentiment_score']:+.4f}</span>
                    </div>
                    <div style="font-size:0.88rem;color:#334155;margin-top:0.35rem;">{body_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_neg:
        st.markdown("#### Most Negative Reviews")
        top_neg = df.nsmallest(top_n, "sentiment_score")
        for _, row in top_neg.iterrows():
            title_txt = html.escape(str(row["title"])) if str(row["title"]).strip() else "Untitled Review"
            body_txt = html.escape(str(row["reviews"])[:360]) + ("..." if len(str(row["reviews"])) > 360 else "")
            st.markdown(
                f"""
                <div class="ba-card" style="border-left:4px solid {BA_RED};">
                    <div style="font-weight:700;color:{BA_NAVY};">{title_txt}
                        <span style="float:right;color:{BA_RED};">Score: {row['sentiment_score']:+.4f}</span>
                    </div>
                    <div style="font-size:0.88rem;color:#334155;margin-top:0.35rem;">{body_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
