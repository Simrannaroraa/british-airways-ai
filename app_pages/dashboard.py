"""
app_pages/dashboard.py
======================
Main Overview Dashboard: KPIs, satisfaction & sentiment distributions,
review trends, and top complaint themes calculated from actual project data.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import (
    BA_BLUE,
    BA_NAVY,
    BA_RED,
    SATISFACTION_COLORS,
    SENTIMENT_COLORS,
    render_kpi_card,
    render_page_header,
)


def render(df: pd.DataFrame | None, topic_recommendations: dict) -> None:
    render_page_header(
        "Executive Customer Satisfaction Overview",
        "Real-time operational intelligence across British Airways passenger reviews, sentiment signals, and complaint themes.",
    )

    if df is None or df.empty:
        st.error(
            "Dataset not loaded. Place `british_airways_reviews.csv` or `processed_reviews.csv` in `data/` "
            "and run `python3 train.py` to populate the dashboard."
        )
        return

    # Interactive filters
    with st.expander("Filter Dashboard Data", expanded=False):
        col_f1, col_f2, col_f3 = st.columns(3)
        sat_options = ["Satisfied", "Neutral", "Dissatisfied"]
        available_sat = [s for s in sat_options if s in df["satisfaction"].unique()]
        selected_sat = col_f1.multiselect(
            "Satisfaction Category", available_sat, default=available_sat
        )

        sent_options = ["positive", "neutral", "negative"]
        available_sent = [s for s in sent_options if s in df["sentiment"].unique()]
        selected_sent = col_f2.multiselect(
            "VADER Sentiment", available_sent, default=available_sent
        )

        min_words = int(df["word_count"].min()) if "word_count" in df.columns else 0
        max_words = int(df["word_count"].max()) if "word_count" in df.columns else 1000
        word_range = col_f3.slider(
            "Review Word Count", min_words, max_words, (min_words, max_words)
        )

    filtered = df[
        df["satisfaction"].isin(selected_sat)
        & df["sentiment"].isin(selected_sent)
        & (df["word_count"] >= word_range[0])
        & (df["word_count"] <= word_range[1])
    ].copy()

    if filtered.empty:
        st.warning("No reviews match the selected filters. Adjust the filters above.")
        return

    total = len(filtered)
    sat_pct = (filtered["satisfaction"] == "Satisfied").mean() * 100
    neu_pct = (filtered["satisfaction"] == "Neutral").mean() * 100
    dis_pct = (filtered["satisfaction"] == "Dissatisfied").mean() * 100
    mean_sent = filtered["sentiment_score"].mean()

    neg_filtered = filtered[
        (filtered["satisfaction"] == "Dissatisfied") & (filtered["topic_label"] != "General Complaint")
    ]
    if not neg_filtered.empty and "topic_label" in neg_filtered.columns:
        top_theme = neg_filtered["topic_label"].value_counts().idxmax()
        top_theme_count = int(neg_filtered["topic_label"].value_counts().iloc[0])
        top_theme_sub = f"{top_theme_count} dissatisfied reviews"
    else:
        top_theme = "N/A"
        top_theme_sub = "No dissatisfied reviews in selection"

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Reviews", f"{total:,}", "Analyzed passenger reviews", accent="blue")
    with k2:
        render_kpi_card("Satisfied", f"{sat_pct:.1f}%", f"{int((filtered['satisfaction']=='Satisfied').sum()):,} reviews", accent="green")
    with k3:
        render_kpi_card("Neutral", f"{neu_pct:.1f}%", f"{int((filtered['satisfaction']=='Neutral').sum()):,} reviews", accent="amber")
    with k4:
        render_kpi_card("Dissatisfied", f"{dis_pct:.1f}%", f"{int((filtered['satisfaction']=='Dissatisfied').sum()):,} reviews", accent="red")
    with k5:
        render_kpi_card("Mean VADER Score", f"{mean_sent:+.3f}", "Compound score [-1, +1]", accent="blue")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Highlight banner for top complaint theme
    st.info(f"**Most Frequently Identified Complaint Theme:** {top_theme} ({top_theme_sub})")

    # Row 1: Satisfaction & Sentiment Distributions
    c1, c2 = st.columns(2)
    with c1:
        sat_counts = (
            filtered["satisfaction"]
            .value_counts()
            .reindex(["Satisfied", "Neutral", "Dissatisfied"], fill_value=0)
            .reset_index()
        )
        sat_counts.columns = ["Satisfaction", "Reviews"]
        fig_sat = px.bar(
            sat_counts,
            x="Satisfaction",
            y="Reviews",
            color="Satisfaction",
            color_discrete_map=SATISFACTION_COLORS,
            text="Reviews",
            title="Customer Satisfaction Distribution",
        )
        fig_sat.update_traces(textposition="outside")
        fig_sat.update_layout(showlegend=False, margin=dict(t=45, b=20, l=20, r=20), height=360)
        st.plotly_chart(fig_sat, use_container_width=True)

    with c2:
        sent_counts = (
            filtered["sentiment"]
            .value_counts()
            .reindex(["positive", "neutral", "negative"], fill_value=0)
            .reset_index()
        )
        sent_counts.columns = ["Sentiment", "Reviews"]
        fig_sent = px.pie(
            sent_counts,
            names="Sentiment",
            values="Reviews",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            hole=0.48,
            title="VADER Sentiment Breakdown",
        )
        fig_sent.update_traces(textinfo="percent+label")
        fig_sent.update_layout(margin=dict(t=45, b=20, l=20, r=20), height=360)
        st.plotly_chart(fig_sent, use_container_width=True)

    # Row 2: Complaint Themes & Review Length vs Sentiment Insights
    c3, c4 = st.columns(2)
    with c3:
        if not neg_filtered.empty:
            topic_counts = neg_filtered["topic_label"].value_counts().reset_index()
            topic_counts.columns = ["Complaint Theme", "Reviews"]
            fig_topics = px.bar(
                topic_counts.sort_values("Reviews"),
                x="Reviews",
                y="Complaint Theme",
                orientation="h",
                text="Reviews",
                color_discrete_sequence=[BA_RED],
                title="Most Common Customer Complaints (LDA Topics)",
            )
            fig_topics.update_traces(textposition="outside")
            fig_topics.update_layout(margin=dict(t=45, b=20, l=20, r=20), height=360, yaxis_title="")
            st.plotly_chart(fig_topics, use_container_width=True)
        else:
            st.info("No dissatisfied reviews in the current filter selection to chart complaint themes.")

    with c4:
        fig_hist = px.histogram(
            filtered,
            x="word_count",
            color="satisfaction",
            nbins=35,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map=SATISFACTION_COLORS,
            title="Review Length Trends by Satisfaction",
            labels={"word_count": "Word Count", "satisfaction": "Satisfaction"},
        )
        fig_hist.update_layout(margin=dict(t=45, b=20, l=20, r=20), height=360)
        st.plotly_chart(fig_hist, use_container_width=True)

    # Key Insights summary
    avg_len_sat = filtered.loc[filtered["satisfaction"] == "Satisfied", "word_count"].mean()
    avg_len_dis = filtered.loc[filtered["satisfaction"] == "Dissatisfied", "word_count"].mean()
    st.markdown("### Key Dataset Insights")
    ins1, ins2, ins3 = st.columns(3)
    with ins1:
        st.markdown(
            f"<div class='ba-card'><div class='ba-card-title'>Polarization Pattern</div>"
            f"Reviews skew strongly toward positive ({sat_pct:.1f}%) and negative ({dis_pct:.1f}%) extremes, "
            f"with only {neu_pct:.1f}% neutral reviews.</div>",
            unsafe_allow_html=True,
        )
    with ins2:
        len_note = (
            f"Dissatisfied reviews average <b>{avg_len_dis:.0f}</b> words vs. "
            f"<b>{avg_len_sat:.0f}</b> words for satisfied reviews."
            if pd.notna(avg_len_sat) and pd.notna(avg_len_dis)
            else "Adjust filters to compare average review lengths across satisfaction tiers."
        )
        st.markdown(
            f"<div class='ba-card'><div class='ba-card-title'>Detail Depth</div>{len_note}</div>",
            unsafe_allow_html=True,
        )
    with ins3:
        st.markdown(
            f"<div class='ba-card'><div class='ba-card-title'>Primary Operational Focus</div>"
            f"<b>{top_theme}</b> is the leading complaint driver among dissatisfied passengers in this view.</div>",
            unsafe_allow_html=True,
        )
