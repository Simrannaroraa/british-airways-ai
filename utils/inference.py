"""
utils/inference.py
==================
Shared inference, data-loading, and recommendation helpers for the
British Airways Customer Satisfaction Analytics Streamlit application.

Reuses the existing project modules (`utils.preprocessing`, `utils.sentiment`,
`utils.features`, `utils.model_utils`, `utils.topic_modeling`) without
duplicating model logic or substituting dummy predictions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from utils.features import NUMERIC_FEATURE_COLUMNS, add_length_features
from utils.model_utils import load_artifacts
from utils.preprocessing import clean_text, preprocess_dataframe
from utils.sentiment import add_vader_sentiment, vader_sentiment
from utils.topic_modeling import (
    add_dominant_topics,
    assign_dominant_topic,
    get_topic_keywords,
    load_lda_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_TOPIC_RECOMMENDATIONS: Dict[str, Dict[str, Any]] = {
    "0": {
        "label": "Customer Service & Broken Promises",
        "action": "Escalate to customer relations; audit cases where staff commitments ('told', 'would') were not honored.",
    },
    "1": {
        "label": "Flight Delays, Cancellations & Baggage",
        "action": "Investigate on-time performance and baggage handling at Heathrow specifically; proactively notify affected passengers.",
    },
    "2": {
        "label": "Business Class Boarding & Onboard Experience",
        "action": "Review boarding process and seat/food experience for business-class passengers.",
    },
    "3": {
        "label": "Cabin Crew, Seating & Food Service",
        "action": "Share feedback with cabin crew training programs; review seating and catering quality.",
    },
    "default": {
        "label": "General Complaint",
        "action": "Review manually — no strong single theme detected by the topic model.",
    },
}


def load_ml_artifacts(models_dir: Path = MODELS_DIR) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """
    Load the trained classifier, TF-IDF vectorizer, label encoder, and metadata.
    Raises FileNotFoundError if any required artifact is missing.
    """
    required = ["trained_model.pkl", "tfidf_vectorizer.pkl", "label_encoder.pkl"]
    missing = [f for f in required if not (models_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s) in `{models_dir}`: {', '.join(missing)}. "
            "Run `python3 train.py` or `notebooks/03_Model_Training.ipynb` to generate them."
        )

    model, vectorizer = load_artifacts(models_dir)
    label_encoder = joblib.load(models_dir / "label_encoder.pkl")

    metadata_path = models_dir / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    return model, vectorizer, label_encoder, metadata


def load_topic_bundle(models_dir: Path = MODELS_DIR) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load the LDA model, dictionary, and topic recommendations mapping.
    Returns (lda_model, dictionary, topic_recommendations).
    """
    lda_model, dictionary = load_lda_artifacts(models_dir)
    rec_path = models_dir / "topic_recommendations.json"
    if rec_path.exists():
        recommendations = json.loads(rec_path.read_text())
    else:
        recommendations = dict(DEFAULT_TOPIC_RECOMMENDATIONS)

    if lda_model is not None:
        kw_map = get_topic_keywords(lda_model, num_words=12)
        for tid, kws in kw_map.items():
            key = str(tid)
            if key in recommendations and "top_keywords" not in recommendations[key]:
                recommendations[key]["top_keywords"] = kws

    return lda_model, dictionary, recommendations


def load_project_dataset(
    data_dir: Path = DATA_DIR,
    lda_model=None,
    lda_dictionary=None,
    topic_recommendations: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load `data/processed_reviews.csv` (or build it in memory from
    `data/british_airways_reviews.csv` if only the raw CSV exists) and enrich
    negative/all reviews with LDA topic assignments.
    """
    processed_path = data_dir / "processed_reviews.csv"
    raw_path = data_dir / "british_airways_reviews.csv"

    if processed_path.exists():
        df = pd.read_csv(processed_path)
    elif raw_path.exists():
        df = pd.read_csv(raw_path)
        unnamed_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)
        df = df.dropna(subset=["reviews"]).drop_duplicates(subset=["reviews"]).reset_index(drop=True)
        df["title"] = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
        df = preprocess_dataframe(df, text_column="reviews", output_column="clean_review")
        df = df[df["clean_review"].str.strip() != ""].reset_index(drop=True)
        df = add_length_features(df, text_column="reviews", title_column="title")
        df = add_vader_sentiment(df, text_column="reviews")
        label_map = {"positive": "Satisfied", "neutral": "Neutral", "negative": "Dissatisfied"}
        df["satisfaction"] = df["sentiment"].map(label_map)
    else:
        raise FileNotFoundError(
            f"No dataset found in `{data_dir}`. Place `british_airways_reviews.csv` "
            "or `processed_reviews.csv` in `data/`."
        )

    df["title"] = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
    df["reviews"] = df["reviews"].fillna("").astype(str)
    df["clean_review"] = df.get("clean_review", pd.Series([""] * len(df))).fillna("").astype(str)

    recs = topic_recommendations or DEFAULT_TOPIC_RECOMMENDATIONS

    if lda_model is not None and lda_dictionary is not None:
        df = add_dominant_topics(df, lda_model, lda_dictionary, text_column="clean_review")
        df["topic_label"] = df["dominant_topic"].map(
            lambda tid: recs.get(str(tid), recs.get("default", DEFAULT_TOPIC_RECOMMENDATIONS["default"]))["label"]
        )
        df["recommended_action"] = df["dominant_topic"].map(
            lambda tid: recs.get(str(tid), recs.get("default", DEFAULT_TOPIC_RECOMMENDATIONS["default"]))["action"]
        )
    else:
        df["dominant_topic"] = -1
        df["topic_probability"] = 0.0
        df["topic_label"] = "Unavailable"
        df["recommended_action"] = "Load LDA model artifacts to enable topic-based recommendations."

    return df


def build_feature_matrix(
    titles: pd.Series,
    reviews: pd.Series,
    cleaned_reviews: pd.Series,
    vectorizer,
) -> csr_matrix:
    """Build the exact [TF-IDF | review_length, word_count, title_length] matrix."""
    tfidf_mat = vectorizer.transform(cleaned_reviews.fillna("").astype(str))
    numeric_df = pd.DataFrame(
        {
            "review_length": reviews.astype(str).str.len(),
            "word_count": reviews.astype(str).str.split().apply(len),
            "title_length": titles.astype(str).str.len(),
        }
    )
    numeric_sparse = csr_matrix(numeric_df[NUMERIC_FEATURE_COLUMNS].to_numpy(dtype=float))
    return hstack([tfidf_mat, numeric_sparse]).tocsr()


def generate_rule_based_recommendation(
    satisfaction: str,
    topic_entry: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Deterministic rule-based recommendation engine.
    Returns (summary_headline, detailed_action).
    """
    if satisfaction == "Satisfied":
        return (
            "Highlight Positive Customer Experience",
            "Positive experience — consider featuring in customer testimonials and recognizing the flight/cabin crew.",
        )
    if satisfaction == "Neutral":
        return (
            "Monitor Mixed Feedback",
            "Mixed experience — monitor for recurring themes across similar routes and service touchpoints.",
        )

    if topic_entry and topic_entry.get("label") and topic_entry["label"] != "General Complaint":
        return (
            f"Priority Follow-Up: {topic_entry['label']}",
            f"Negative experience — prioritize for customer relations follow-up. {topic_entry['action']}",
        )

    return (
        "Priority Follow-Up: General Complaint",
        "Negative experience — prioritize for customer relations follow-up and manual review.",
    )


def analyze_single_review(
    title: str,
    review: str,
    model,
    vectorizer,
    label_encoder,
    lda_model=None,
    lda_dictionary=None,
    topic_recommendations: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run the full prediction pipeline on a single review:
    - ML classifier prediction + class probabilities (from TF-IDF + length features)
    - VADER sentiment label + compound score (kept separate from classifier)
    - LDA dominant topic + probability + rule-based recommendation
    """
    title_str = (title or "").strip()
    review_str = (review or "").strip()
    cleaned = clean_text(review_str)

    sentiment_label, sentiment_score = vader_sentiment(review_str)

    X = build_feature_matrix(
        pd.Series([title_str]),
        pd.Series([review_str]),
        pd.Series([cleaned]),
        vectorizer,
    )
    pred_idx = model.predict(X)[0]
    predicted_satisfaction = str(label_encoder.inverse_transform([pred_idx])[0])

    probabilities: Dict[str, float] = {}
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        probabilities = {str(cls): float(p) for cls, p in zip(label_encoder.classes_, probs)}
        confidence = float(max(probs))

    recs = topic_recommendations or DEFAULT_TOPIC_RECOMMENDATIONS
    topic_id = -1
    topic_prob = 0.0
    topic_entry = recs.get("default", DEFAULT_TOPIC_RECOMMENDATIONS["default"])

    if lda_model is not None and lda_dictionary is not None and cleaned:
        topic_id, topic_prob = assign_dominant_topic(lda_model, lda_dictionary, cleaned.split())
        if topic_id != -1:
            topic_entry = recs.get(str(topic_id), topic_entry)

    rec_title, rec_action = generate_rule_based_recommendation(predicted_satisfaction, topic_entry)

    return {
        "satisfaction": predicted_satisfaction,
        "confidence": confidence,
        "probabilities": probabilities,
        "sentiment": sentiment_label,
        "sentiment_score": float(sentiment_score),
        "topic_id": int(topic_id),
        "topic_label": topic_entry.get("label", "General Complaint"),
        "topic_probability": float(topic_prob),
        "topic_keywords": topic_entry.get("top_keywords", []),
        "recommendation_title": rec_title,
        "recommendation_action": rec_action,
        "cleaned_text": cleaned,
    }


def analyze_batch_dataframe(
    df: pd.DataFrame,
    review_col: str,
    title_col: Optional[str],
    model,
    vectorizer,
    label_encoder,
    lda_model=None,
    lda_dictionary=None,
    topic_recommendations: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Run batch prediction, VADER sentiment, and LDA topic assignment on a DataFrame.
    """
    out = df.copy()
    reviews = out[review_col].fillna("").astype(str)
    titles = out[title_col].fillna("").astype(str) if title_col and title_col in out.columns else pd.Series([""] * len(out))

    cleaned = reviews.apply(clean_text)
    X = build_feature_matrix(titles, reviews, cleaned, vectorizer)

    pred_indices = model.predict(X)
    out["predicted_satisfaction"] = label_encoder.inverse_transform(pred_indices)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        out["prediction_confidence"] = probs.max(axis=1).round(4)
        for idx, cls in enumerate(label_encoder.classes_):
            out[f"prob_{str(cls).lower()}"] = probs[:, idx].round(4)

    vader_results = reviews.apply(vader_sentiment)
    out["vader_sentiment"] = vader_results.apply(lambda r: r[0])
    out["vader_compound_score"] = vader_results.apply(lambda r: round(float(r[1]), 4))

    recs = topic_recommendations or DEFAULT_TOPIC_RECOMMENDATIONS
    if lda_model is not None and lda_dictionary is not None:
        topic_results = cleaned.apply(lambda c: assign_dominant_topic(lda_model, lda_dictionary, c.split()))
        out["topic_id"] = topic_results.apply(lambda x: x[0])
        out["topic_probability"] = topic_results.apply(lambda x: round(float(x[1]), 4))
        out["identified_topic"] = out["topic_id"].map(
            lambda tid: recs.get(str(tid), recs.get("default", DEFAULT_TOPIC_RECOMMENDATIONS["default"]))["label"]
        )
    else:
        out["topic_id"] = -1
        out["topic_probability"] = 0.0
        out["identified_topic"] = "Unavailable"

    out["recommended_action"] = [
        generate_rule_based_recommendation(
            sat,
            recs.get(str(tid), recs.get("default", DEFAULT_TOPIC_RECOMMENDATIONS["default"])),
        )[1]
        for sat, tid in zip(out["predicted_satisfaction"], out["topic_id"])
    ]
    return out
