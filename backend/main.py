"""
backend/main.py
================
FastAPI inference service for the British Airways Customer Satisfaction
Prediction & Recommendation System.

Loads the artifacts trained in `notebooks/03_Model_Training.ipynb`
(`models/trained_model.pkl`, `models/tfidf_vectorizer.pkl`,
`models/label_encoder.pkl`) and exposes:

- POST /predict        -> predict satisfaction for a single review
- POST /predict/batch   -> predict satisfaction for a list of reviews
- GET  /health          -> service + model health check
- GET  /model/info      -> metadata about the loaded model

Run locally with:
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Make the project root importable so `utils` resolves regardless of the
# working directory the server is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.preprocessing import clean_text
from utils.sentiment import vader_sentiment
from utils.features import NUMERIC_FEATURE_COLUMNS
from utils.model_utils import load_artifacts
from utils.topic_modeling import assign_dominant_topic

MODELS_DIR = PROJECT_ROOT / "models"

app = FastAPI(
    title="British Airways Customer Satisfaction API",
    description=(
        "Predicts customer satisfaction (Satisfied / Neutral / Dissatisfied) "
        "from free-text airline reviews, plus lightweight recommendation hints "
        "based on detected complaint themes."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading (once, at startup)
# ---------------------------------------------------------------------------
_model = None
_vectorizer = None
_label_encoder = None
_metadata = {}
_lda_model = None
_lda_dictionary = None
_topic_recommendations = {}


def _load_model_artifacts() -> None:
    global _model, _vectorizer, _label_encoder, _metadata
    global _lda_model, _lda_dictionary, _topic_recommendations
    import joblib

    _model, _vectorizer = load_artifacts(MODELS_DIR)
    _label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")

    metadata_path = MODELS_DIR / "model_metadata.json"
    if metadata_path.exists():
        _metadata = json.loads(metadata_path.read_text())

    # Topic model artifacts (from 04_Topic_Modeling.ipynb) are optional --
    # the API still works without them, falling back to a generic message.
    lda_path = MODELS_DIR / "lda_model.gensim"
    dict_path = MODELS_DIR / "lda_dictionary.gensim"
    topics_path = MODELS_DIR / "topic_recommendations.json"

    if lda_path.exists() and dict_path.exists():
        from gensim.models import LdaModel
        from gensim import corpora

        _lda_model = LdaModel.load(str(lda_path))
        _lda_dictionary = corpora.Dictionary.load(str(dict_path))

    if topics_path.exists():
        _topic_recommendations = json.loads(topics_path.read_text())


@app.on_event("startup")
def startup_event() -> None:
    try:
        _load_model_artifacts()
    except FileNotFoundError:
        # Artifacts not trained yet -- the API still starts so /health can
        # report the problem clearly instead of crashing the process.
        pass


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ReviewRequest(BaseModel):
    title: str = Field(default="", description="Review title (optional)")
    review: str = Field(..., description="Full review text")


class BatchReviewRequest(BaseModel):
    reviews: List[ReviewRequest]


class PredictionResponse(BaseModel):
    satisfaction: str
    confidence: float
    sentiment: str
    sentiment_score: float
    class_probabilities: dict
    recommendation: str


# ---------------------------------------------------------------------------
# Topic-model-based recommendations (from 04_Topic_Modeling.ipynb)
# ---------------------------------------------------------------------------
def _topic_based_theme(cleaned_text: str) -> tuple[str, str] | None:
    """
    Look up the dominant LDA topic for a cleaned review and return
    (label, action) from the saved topic_recommendations.json mapping.
    Returns None if the topic model isn't loaded or no topic could be
    assigned (e.g. all tokens were out-of-vocabulary).
    """
    if _lda_model is None or _lda_dictionary is None or not _topic_recommendations:
        return None

    tokens = cleaned_text.split()
    topic_id, probability = assign_dominant_topic(_lda_model, _lda_dictionary, tokens)

    if topic_id == -1:
        entry = _topic_recommendations.get("default")
    else:
        entry = _topic_recommendations.get(str(topic_id), _topic_recommendations.get("default"))

    if not entry:
        return None
    return entry["label"], entry["action"]


def _recommend_action(satisfaction: str, raw_text: str, cleaned_text: str) -> str:
    if satisfaction == "Satisfied":
        base = "Positive experience -- consider highlighting in customer testimonials."
    elif satisfaction == "Neutral":
        base = "Mixed experience -- monitor for recurring themes across similar reviews."
    else:
        base = "Negative experience -- prioritize for follow-up."

    # Topic modeling was trained on negative reviews specifically (see notebook 04),
    # so theme-based recommendations are most meaningful for Dissatisfied predictions.
    if satisfaction == "Dissatisfied":
        theme = _topic_based_theme(cleaned_text)
        if theme is not None:
            label, action = theme
            return f"{base} Detected theme: {label}. Suggested action: {action}"

    return base


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "model_loaded": _model is not None,
    }


@app.get("/model/info")
def model_info():
    if not _metadata:
        raise HTTPException(status_code=404, detail="Model metadata not found. Train the model first.")
    return _metadata


def _predict_one(title: str, review: str) -> PredictionResponse:
    if _model is None or _vectorizer is None or _label_encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Run 03_Model_Training.ipynb first to produce "
                   "models/trained_model.pkl, tfidf_vectorizer.pkl and label_encoder.pkl.",
        )

    cleaned = clean_text(review)
    sentiment_label, sentiment_score = vader_sentiment(review)

    tfidf_vec = _vectorizer.transform([cleaned])

    numeric_values = {
        "review_length": len(review),
        "word_count": len(review.split()),
        "title_length": len(title),
    }
    import numpy as np
    from scipy.sparse import hstack, csr_matrix

    numeric_row = np.array([[numeric_values[c] for c in NUMERIC_FEATURE_COLUMNS]], dtype=float)
    X = hstack([tfidf_vec, csr_matrix(numeric_row)]).tocsr()

    pred_idx = _model.predict(X)[0]
    predicted_label = _label_encoder.inverse_transform([pred_idx])[0]

    proba = {}
    confidence = 1.0
    if hasattr(_model, "predict_proba"):
        probs = _model.predict_proba(X)[0]
        proba = {
            cls: float(p) for cls, p in zip(_label_encoder.classes_, probs)
        }
        confidence = float(max(probs))

    return PredictionResponse(
        satisfaction=str(predicted_label),
        confidence=confidence,
        sentiment=sentiment_label,
        sentiment_score=sentiment_score,
        class_probabilities=proba,
        recommendation=_recommend_action(str(predicted_label), review, cleaned),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ReviewRequest):
    return _predict_one(request.title, request.review)


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(request: BatchReviewRequest):
    return [_predict_one(r.title, r.review) for r in request.reviews]
from mangum import Mangum

handler = Mangum(app)