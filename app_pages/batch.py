"""
app_pages/batch.py
==================
Batch Review Analysis: upload a CSV, validate & auto-detect review column,
run trained model + VADER + LDA across all valid rows, show summary charts,
and download enriched results as CSV.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import SATISFACTION_COLORS, render_kpi_card, render_page_header
from utils.inference import analyze_batch_dataframe

REVIEW_CANDIDATES = ["reviews", "review", "review_text", "text", "comment", "comments", "feedback", "body", "content"]
TITLE_CANDIDATES = ["title", "headline", "summary", "subject"]


def _detect_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        if any(cand in col.lower() for cand in candidates):
            return col
    return None


def render(
    model,
    vectorizer,
    label_encoder,
    lda_model,
    lda_dictionary,
    topic_recommendations: dict,
) -> None:
    render_page_header(
        "Batch Review Analysis",
        "Upload a CSV file of customer reviews to generate satisfaction predictions, VADER sentiment scores, LDA topics, and downloadable reports.",
    )

    if model is None or vectorizer is None or label_encoder is None:
        st.error("Trained model artifacts are missing. Run `python3 train.py` first.")
        return

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is None:
        st.info("Upload a CSV containing a review text column (for example: `reviews`, `review_text`, or `text`).")
        return

    try:
        raw_df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty.")
        return
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}")
        return

    if raw_df.empty or len(raw_df.columns) == 0:
        st.error("The uploaded CSV contains no rows or columns.")
        return

    # Drop unnamed index artifacts if present
    unnamed = [c for c in raw_df.columns if c.lower().startswith("unnamed")]
    if unnamed:
        raw_df = raw_df.drop(columns=unnamed)

    text_cols = [
        c
        for c in raw_df.columns
        if pd.api.types.is_string_dtype(raw_df[c]) or pd.api.types.is_object_dtype(raw_df[c])
    ]
    if not text_cols:
        st.error("No text columns were found in the uploaded CSV. Please include a column with review text.")
        return

    detected_review = _detect_column(list(raw_df.columns), REVIEW_CANDIDATES) or text_cols[0]
    detected_title = _detect_column(list(raw_df.columns), TITLE_CANDIDATES)

    c1, c2 = st.columns(2)
    review_col = c1.selectbox(
        "Review Text Column",
        options=list(raw_df.columns),
        index=list(raw_df.columns).index(detected_review),
    )
    title_options = ["(None)"] + list(raw_df.columns)
    title_idx = title_options.index(detected_title) if detected_title in title_options else 0
    title_choice = c2.selectbox("Review Title Column (optional)", options=title_options, index=title_idx)
    title_col = None if title_choice == "(None)" else title_choice

    valid_mask = raw_df[review_col].notna() & (raw_df[review_col].astype(str).str.strip() != "")
    valid_df = raw_df[valid_mask].copy()
    skipped_count = len(raw_df) - len(valid_df)

    if valid_df.empty:
        st.error(f"Column `{review_col}` contains no non-empty review text.")
        return

    if skipped_count > 0:
        st.warning(f"Skipped {skipped_count} row(s) with empty `{review_col}` values.")

    if st.button("Run Batch Analysis", type="primary"):
        with st.spinner(f"Analyzing {len(valid_df):,} reviews..."):
            results_df = analyze_batch_dataframe(
                valid_df,
                review_col=review_col,
                title_col=title_col,
                model=model,
                vectorizer=vectorizer,
                label_encoder=label_encoder,
                lda_model=lda_model,
                lda_dictionary=lda_dictionary,
                topic_recommendations=topic_recommendations,
            )
        st.session_state["batch_results"] = results_df

    results_df = st.session_state.get("batch_results")
    if results_df is None:
        st.caption(f"Preview of uploaded data ({len(valid_df):,} valid rows):")
        st.dataframe(valid_df.head(5), use_container_width=True)
        return

    total = len(results_df)
    sat_pct = (results_df["predicted_satisfaction"] == "Satisfied").mean() * 100
    dis_pct = (results_df["predicted_satisfaction"] == "Dissatisfied").mean() * 100
    mean_vader = results_df["vader_compound_score"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Analyzed Reviews", f"{total:,}", accent="blue")
    with k2:
        render_kpi_card("Predicted Satisfied", f"{sat_pct:.1f}%", accent="green")
    with k3:
        render_kpi_card("Predicted Dissatisfied", f"{dis_pct:.1f}%", accent="red")
    with k4:
        render_kpi_card("Mean VADER Score", f"{mean_vader:+.3f}", accent="blue")

    ch1, ch2 = st.columns(2)
    with ch1:
        sat_counts = results_df["predicted_satisfaction"].value_counts().reset_index()
        sat_counts.columns = ["Satisfaction", "Count"]
        fig = px.bar(
            sat_counts,
            x="Satisfaction",
            y="Count",
            color="Satisfaction",
            color_discrete_map=SATISFACTION_COLORS,
            text="Count",
            title="Predicted Satisfaction Breakdown",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=320, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    with ch2:
        topic_counts = results_df["identified_topic"].value_counts().reset_index()
        topic_counts.columns = ["Topic", "Count"]
        fig2 = px.bar(
            topic_counts.sort_values("Count"),
            x="Count",
            y="Topic",
            orientation="h",
            text="Count",
            title="Identified Topics Across Batch",
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(height=320, margin=dict(t=45, b=20, l=20, r=20), yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Prediction Results")
    st.dataframe(results_df, use_container_width=True, height=380)

    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Batch Results (CSV)",
        data=csv_bytes,
        file_name="ba_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )
