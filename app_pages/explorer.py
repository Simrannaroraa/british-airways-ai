"""
app_pages/explorer.py
=====================
Searchable, filterable Review Explorer with CSV export of filtered results.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.styles import render_page_header


def render(df: pd.DataFrame | None) -> None:
    render_page_header(
        "Review Explorer",
        "Search and filter individual British Airways reviews by satisfaction, VADER sentiment, LDA topic, and keywords.",
    )

    if df is None or df.empty:
        st.error("Dataset not loaded. Place `british_airways_reviews.csv` or `processed_reviews.csv` in `data/`.")
        return

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    sat_opts = sorted(df["satisfaction"].dropna().unique().tolist())
    sent_opts = sorted(df["sentiment"].dropna().unique().tolist())
    topic_opts = sorted(df["topic_label"].dropna().unique().tolist())

    sel_sat = c1.multiselect("Satisfaction", sat_opts, default=sat_opts)
    sel_sent = c2.multiselect("Sentiment", sent_opts, default=sent_opts)
    sel_topic = c3.multiselect("Identified Topic", topic_opts, default=topic_opts)
    keyword = c4.text_input("Search Keywords", placeholder="e.g. heathrow, luggage, crew...")

    filtered = df[
        df["satisfaction"].isin(sel_sat)
        & df["sentiment"].isin(sel_sent)
        & df["topic_label"].isin(sel_topic)
    ].copy()

    if keyword.strip():
        q = keyword.strip()
        mask = (
            filtered["title"].str.contains(q, case=False, na=False)
            | filtered["reviews"].str.contains(q, case=False, na=False)
        )
        filtered = filtered[mask]

    st.markdown(f"Showing **{len(filtered):,}** of **{len(df):,}** reviews")

    display_cols = [
        "title",
        "reviews",
        "satisfaction",
        "sentiment",
        "sentiment_score",
        "topic_label",
    ]
    available_cols = [c for c in display_cols if c in filtered.columns]
    renamed = filtered[available_cols].rename(
        columns={
            "title": "Review Title",
            "reviews": "Review Text",
            "satisfaction": "Predicted Satisfaction",
            "sentiment": "Sentiment",
            "sentiment_score": "Sentiment Score",
            "topic_label": "Identified Topic",
        }
    )

    st.dataframe(renamed, use_container_width=True, height=480)

    csv_data = renamed.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Reviews (CSV)",
        data=csv_data,
        file_name="ba_filtered_reviews.csv",
        mime="text/csv",
        type="primary",
    )
