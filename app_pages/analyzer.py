"""
app_pages/analyzer.py
=====================
AI Customer Review Analyzer: single-review prediction using the trained
ML classifier, separate VADER sentiment scoring, LDA topic detection,
and rule-based operational recommendations.
"""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import (
    BA_BLUE,
    BA_NAVY,
    SATISFACTION_COLORS,
    SENTIMENT_COLORS,
    render_badge,
    render_page_header,
)
from utils.inference import analyze_single_review

SAMPLE_REVIEWS = {
    "Select a sample review...": ("", ""),
    "Positive — Cabin Crew & Comfort": (
        "Wonderful crew on LHR to JFK",
        "Flew British Airways from London Heathrow to New York and had an excellent experience. "
        "The cabin crew were attentive, warm, and professional throughout. Boarding was smooth, "
        "the seat was comfortable, and the meal service exceeded expectations.",
    ),
    "Negative — Delays & Lost Baggage": (
        "Cancelled flight and missing luggage at Heathrow",
        "Flight delayed by four hours at London Heathrow and then cancelled with almost no communication "
        "from ground staff. We were rebooked the next day, but my luggage never arrived and customer "
        "service gave me conflicting answers for days.",
    ),
    "Mixed — Good Crew, Dated Seat": (
        "Average flight with mixed impressions",
        "The flight departed on time and the cabin crew were polite, though the seat felt worn and "
        "the food was fairly standard for the price paid.",
    ),
}


def render(
    model,
    vectorizer,
    label_encoder,
    lda_model,
    lda_dictionary,
    topic_recommendations: dict,
) -> None:
    render_page_header(
        "AI Customer Review Analyzer",
        "Predict customer satisfaction from free-text reviews using the trained TF-IDF classifier, VADER sentiment, and LDA topic modeling.",
    )

    if model is None or vectorizer is None or label_encoder is None:
        st.error(
            "Trained classification artifacts are missing (`trained_model.pkl`, `tfidf_vectorizer.pkl`, "
            "`label_encoder.pkl`). Run `python3 train.py` to generate them."
        )
        return

    sample_choice = st.selectbox("Load a sample review (optional)", list(SAMPLE_REVIEWS.keys()))
    default_title, default_review = SAMPLE_REVIEWS[sample_choice]

    with st.form("single_review_form"):
        title_input = st.text_input(
            "Review Title (optional)",
            value=default_title,
            placeholder="e.g. Delayed flight at Heathrow",
        )
        review_input = st.text_area(
            "Customer Review Text",
            value=default_review,
            height=170,
            placeholder="Paste a British Airways customer review here...",
        )
        submitted = st.form_submit_button("Analyze Review", type="primary", use_container_width=False)

    if not submitted:
        return

    if not review_input.strip():
        st.warning("Please enter review text before clicking Analyze Review.")
        return

    with st.spinner("Running classification, VADER sentiment, and LDA topic inference..."):
        result = analyze_single_review(
            title=title_input,
            review=review_input,
            model=model,
            vectorizer=vectorizer,
            label_encoder=label_encoder,
            lda_model=lda_model,
            lda_dictionary=lda_dictionary,
            topic_recommendations=topic_recommendations,
        )

    sat = result["satisfaction"]
    sat_color = SATISFACTION_COLORS.get(sat, BA_NAVY)
    sent = result["sentiment"]
    sent_color = SENTIMENT_COLORS.get(sent, BA_NAVY)

    # Summary cards row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="ba-card">
                <div class="ba-card-title">ML Classifier Prediction</div>
                <div style="margin: 0.4rem 0;">{render_badge(sat, sat_color)}</div>
                <div style="font-size:0.86rem;color:#475569;">
                    Model Confidence: <b>{result['confidence']*100:.1f}%</b><br>
                    Source: Trained TF-IDF + Length Classifier
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="ba-card">
                <div class="ba-card-title">VADER Sentiment (Separate Signal)</div>
                <div style="margin: 0.4rem 0;">{render_badge(sent.capitalize(), sent_color)}</div>
                <div style="font-size:0.86rem;color:#475569;">
                    Compound Score: <b>{result['sentiment_score']:+.4f}</b> (range -1 to +1)<br>
                    Lexicon-based score, excluded from ML inputs
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        topic_prob_txt = (
            f"Topic Probability: <b>{result['topic_probability']*100:.1f}%</b>"
            if result["topic_id"] != -1
            else "No strong topic match in LDA vocabulary"
        )
        st.markdown(
            f"""
            <div class="ba-card">
                <div class="ba-card-title">Identified LDA Topic</div>
                <div style="font-weight:700;color:{BA_NAVY};margin:0.35rem 0;">{html.escape(result['topic_label'])}</div>
                <div style="font-size:0.86rem;color:#475569;">{topic_prob_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Probabilities chart + Recommendation
    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        if result["probabilities"]:
            prob_df = pd.DataFrame(
                [
                    {"Satisfaction": k, "Probability": v * 100}
                    for k, v in result["probabilities"].items()
                ]
            ).sort_values("Probability", ascending=True)
            fig = px.bar(
                prob_df,
                x="Probability",
                y="Satisfaction",
                orientation="h",
                color="Satisfaction",
                color_discrete_map=SATISFACTION_COLORS,
                text=prob_df["Probability"].map(lambda x: f"{x:.1f}%"),
                title="Classifier Class Probabilities (%)",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(
                showlegend=False,
                xaxis_range=[0, 108],
                margin=dict(t=45, b=20, l=20, r=20),
                height=290,
                yaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

    with c_right:
        st.markdown(
            f"""
            <div class="ba-card" style="border-left: 4px solid {sat_color};">
                <div class="ba-card-title">Rule-Based Operational Recommendation</div>
                <div style="font-weight:700;color:{BA_NAVY};margin-bottom:0.35rem;">
                    {html.escape(result['recommendation_title'])}
                </div>
                <div style="font-size:0.92rem;color:#334155;line-height:1.5;">
                    {html.escape(result['recommendation_action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["topic_keywords"]:
            pills = "".join(
                f"<span class='ba-keyword-pill'>{html.escape(kw)}</span>"
                for kw in result["topic_keywords"][:10]
            )
            st.markdown(
                f"<div class='ba-card'><div class='ba-card-title'>Topic Keywords</div>{pills}</div>",
                unsafe_allow_html=True,
            )
