"""
streamlit_app.py
================
Main entry point for the British Airways AI Customer Satisfaction Analytics
Streamlit application.

Run locally or on Streamlit Community Cloud with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_pages import (
    analyzer,
    batch,
    dashboard,
    explorer,
    model_info,
    recommendations_page,
    sentiment_page,
    topics_page,
)
from app_pages.styles import inject_global_styles
from utils.inference import (
    DATA_DIR,
    MODELS_DIR,
    load_ml_artifacts,
    load_project_dataset,
    load_topic_bundle,
)

st.set_page_config(
    page_title="British Airways | Customer Satisfaction Analytics",
    page_icon="BA",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()


@st.cache_resource(show_spinner="Loading classification model artifacts...")
def get_ml_bundle():
    try:
        return load_ml_artifacts(MODELS_DIR), None
    except FileNotFoundError as exc:
        return (None, None, None, {}), str(exc)


@st.cache_resource(show_spinner="Loading LDA topic model...")
def get_lda_bundle():
    return load_topic_bundle(MODELS_DIR)


@st.cache_data(show_spinner="Loading British Airways review dataset...")
def get_dataset(_lda_model, _lda_dictionary, _topic_recommendations):
    try:
        df = load_project_dataset(
            DATA_DIR,
            lda_model=_lda_model,
            lda_dictionary=_lda_dictionary,
            topic_recommendations=_topic_recommendations,
        )
        return df, None
    except FileNotFoundError as exc:
        return None, str(exc)


(model, vectorizer, label_encoder, metadata), ml_error = get_ml_bundle()
lda_model, lda_dictionary, topic_recommendations = get_lda_bundle()
df, data_error = get_dataset(lda_model, lda_dictionary, topic_recommendations)

# Sidebar Navigation
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.8rem 0;">
            <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.1em;color:#93C5FD;font-weight:700;">
                British Airways
            </div>
            <div style="font-size:1.2rem;font-weight:700;color:#FFFFFF;margin-top:0.15rem;">
                Customer Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    PAGES = [
        "Main Dashboard",
        "AI Review Analyzer",
        "Batch Review Analysis",
        "Sentiment Analysis",
        "Topic Modelling",
        "Recommendations & Insights",
        "Review Explorer",
        "Model Information",
    ]
    selected_page = st.radio("Navigation", PAGES, label_visibility="collapsed")

    st.divider()
    st.caption("System Status")
    st.markdown(f"- Classifier: **{'Ready' if model is not None else 'Missing'}**")
    st.markdown(f"- LDA Topics: **{'Ready' if lda_model is not None else 'Missing'}**")
    st.markdown(f"- Dataset: **{f'{len(df):,} rows' if df is not None else 'Missing'}**")

if ml_error:
    st.warning(ml_error)
if data_error:
    st.warning(data_error)

# Route to selected page
if selected_page == "Main Dashboard":
    dashboard.render(df, topic_recommendations)
elif selected_page == "AI Review Analyzer":
    analyzer.render(model, vectorizer, label_encoder, lda_model, lda_dictionary, topic_recommendations)
elif selected_page == "Batch Review Analysis":
    batch.render(model, vectorizer, label_encoder, lda_model, lda_dictionary, topic_recommendations)
elif selected_page == "Sentiment Analysis":
    sentiment_page.render(df)
elif selected_page == "Topic Modelling":
    topics_page.render(df, lda_model, lda_dictionary, topic_recommendations)
elif selected_page == "Recommendations & Insights":
    recommendations_page.render(df, topic_recommendations)
elif selected_page == "Review Explorer":
    explorer.render(df)
elif selected_page == "Model Information":
    model_info.render(metadata)
