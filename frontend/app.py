"""
frontend/app.py
================
Streamlit demo UI for the British Airways Customer Satisfaction
Prediction & Recommendation System.

Loads model artifacts directly (no network hop to the backend needed),
so it can be run standalone with:

    streamlit run frontend/app.py

Or, to demo the full backend + frontend stack together, start the API
first (`uvicorn backend.main:app --reload`) and set USE_BACKEND_API=True
below to call it over HTTP instead.
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json

from utils.preprocessing import clean_text
from utils.sentiment import vader_sentiment
from utils.features import NUMERIC_FEATURE_COLUMNS
from utils.model_utils import load_artifacts
from utils.topic_modeling import assign_dominant_topic

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="BA Customer Satisfaction Predictor",
    page_icon="✈️",
    layout="centered",
)


@st.cache_resource
def get_artifacts():
    import joblib

    model, vectorizer = load_artifacts(MODELS_DIR)
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
    return model, vectorizer, label_encoder


@st.cache_resource
def get_topic_artifacts():
    """Load the LDA topic model + recommendation mapping, if present.
    Returns (lda_model, dictionary, recommendations) or (None, None, {})
    if 04_Topic_Modeling.ipynb hasn't been run yet."""
    lda_path = MODELS_DIR / "lda_model.gensim"
    dict_path = MODELS_DIR / "lda_dictionary.gensim"
    topics_path = MODELS_DIR / "topic_recommendations.json"

    if not (lda_path.exists() and dict_path.exists()):
        return None, None, {}

    from gensim.models import LdaModel
    from gensim import corpora

    lda_model = LdaModel.load(str(lda_path))
    dictionary = corpora.Dictionary.load(str(dict_path))
    recommendations = json.loads(topics_path.read_text()) if topics_path.exists() else {}
    return lda_model, dictionary, recommendations


def get_topic_recommendation(cleaned_text: str, lda_model, dictionary, recommendations: dict):
    if lda_model is None or dictionary is None or not recommendations:
        return None
    tokens = cleaned_text.split()
    topic_id, _prob = assign_dominant_topic(lda_model, dictionary, tokens)
    entry = recommendations.get(str(topic_id), recommendations.get("default"))
    return entry


def predict(title: str, review: str, model, vectorizer, label_encoder):
    cleaned = clean_text(review)
    sentiment_label, sentiment_score = vader_sentiment(review)

    tfidf_vec = vectorizer.transform([cleaned])
    numeric_values = {
        "review_length": len(review),
        "word_count": len(review.split()),
        "title_length": len(title),
    }
    numeric_row = np.array([[numeric_values[c] for c in NUMERIC_FEATURE_COLUMNS]], dtype=float)
    X = hstack([tfidf_vec, csr_matrix(numeric_row)]).tocsr()

    pred_idx = model.predict(X)[0]
    predicted_label = label_encoder.inverse_transform([pred_idx])[0]

    proba = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        proba = pd.Series(probs, index=label_encoder.classes_).sort_values(ascending=False)

    return predicted_label, sentiment_label, sentiment_score, proba, cleaned


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("✈️ British Airways Customer Satisfaction Predictor")
st.caption(
    "Paste a review below to predict customer satisfaction and see suggested "
    "follow-up actions. Model trained on 1,300 real customer reviews."
)

with st.expander("ℹ️ About the model & its limitations", expanded=False):
    st.markdown(
        """
        - The source dataset contains only free-text reviews — **no star rating**.
        - The `Satisfied` / `Neutral` / `Dissatisfied` label is **derived from VADER
          sentiment analysis** on the review text, not an independently verified
          satisfaction score.
        - The model predicts this proxy label from TF-IDF text features and review
          length metadata (sentiment score itself is excluded from the model inputs
          to avoid leaking the label).
        - Treat predictions as directional signal for triage, not ground truth.
        """
    )

try:
    model, vectorizer, label_encoder = get_artifacts()
    model_ready = True
except FileNotFoundError:
    model_ready = False
    st.error(
        "Model artifacts not found. Run `notebooks/03_Model_Training.ipynb` first "
        "to generate `models/trained_model.pkl`, `tfidf_vectorizer.pkl` and "
        "`label_encoder.pkl`."
    )

lda_model, lda_dictionary, topic_recommendations = get_topic_artifacts()
if not topic_recommendations:
    st.info(
        "Topic model not found — theme-based recommendations will be generic. "
        "Run `notebooks/04_Topic_Modeling.ipynb` to enable them.",
        icon="ℹ️",
    )

title_input = st.text_input("Review title (optional)", placeholder="e.g. Great flight experience")
review_input = st.text_area(
    "Review text",
    height=180,
    placeholder="Paste a British Airways customer review here...",
)

if st.button("Predict Satisfaction", type="primary", disabled=not model_ready):
    if not review_input.strip():
        st.warning("Please enter some review text first.")
    else:
        label, sentiment, score, proba, cleaned = predict(
            title_input, review_input, model, vectorizer, label_encoder
        )

        color = {"Satisfied": "green", "Neutral": "orange", "Dissatisfied": "red"}.get(label, "gray")
        st.markdown(f"### Prediction: :{color}[{label}]")

        col1, col2 = st.columns(2)
        col1.metric("VADER Sentiment", sentiment.capitalize())
        col2.metric("Sentiment Score", f"{score:.3f}")

        if proba is not None:
            st.write("**Class probabilities:**")
            st.bar_chart(proba)

        st.write("**Suggested action:**")
        if label == "Satisfied":
            st.success("Positive experience — consider highlighting in customer testimonials.")
        elif label == "Neutral":
            st.info("Mixed experience — monitor for recurring themes across similar reviews.")
        else:
            st.error("Negative experience — prioritize for customer relations follow-up.")

        # Theme detection uses the LDA topic model trained in 04_Topic_Modeling.ipynb
        # (trained on negative reviews), so it's most meaningful for Dissatisfied predictions.
        if label == "Dissatisfied":
            theme = get_topic_recommendation(cleaned, lda_model, lda_dictionary, topic_recommendations)
            if theme is not None:
                st.write(f"**Detected theme:** {theme['label']}")
                st.write(f"**Recommended action:** {theme['action']}")

st.divider()
st.caption(
    "Built for the British Airways AI Customer Satisfaction Prediction project. "
    "See the project README for full methodology and limitations."
)
