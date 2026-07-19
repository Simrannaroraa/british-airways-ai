"""
sentiment.py
============
Sentiment-scoring utilities.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is used as the
primary sentiment engine because it is fast, needs no GPU/model download,
and works well on short, informal review text. An optional DistilBERT
transformer path is provided for comparison when `transformers`/`torch`
are available (this is not a hard dependency of the project).

Because the raw dataset has no explicit star rating or satisfaction
label, the VADER-derived `sentiment` label is used downstream as a
*proxy* target for the supervised model in notebook 03. This is a
deliberate, documented design decision -- see the README for details.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_ANALYZER = SentimentIntensityAnalyzer()


def vader_sentiment(text: str) -> Tuple[str, float]:
    """
    Score a single piece of text with VADER.

    Returns
    -------
    (label, compound_score) : Tuple[str, float]
        label is one of {"positive", "neutral", "negative"}.
        compound_score is VADER's compound score in [-1, 1].
    """
    if not isinstance(text, str) or not text.strip():
        return "neutral", 0.0

    scores = _ANALYZER.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return label, compound


def add_vader_sentiment(
    df: pd.DataFrame, text_column: str = "reviews"
) -> pd.DataFrame:
    """
    Add `sentiment` (categorical) and `sentiment_score` (float, VADER
    compound) columns to `df`, computed from `text_column`.

    Uses the *raw* review text (not the stopword-stripped clean_review)
    because VADER's lexicon relies on intensifiers, negations and
    punctuation that preprocessing removes.
    """
    out = df.copy()
    results = out[text_column].astype(str).apply(vader_sentiment)
    out["sentiment"] = results.apply(lambda r: r[0])
    out["sentiment_score"] = results.apply(lambda r: r[1])
    return out


def add_distilbert_sentiment(
    df: pd.DataFrame, text_column: str = "reviews", batch_size: int = 16
) -> pd.DataFrame:
    """
    Optional comparison path using a pretrained DistilBERT sentiment
    classifier (`distilbert-base-uncased-finetuned-sst-2-english`).

    Adds `sentiment_bert` and `sentiment_bert_score` columns. Requires
    the `transformers` and `torch` packages; raises ImportError with a
    clear message if they are not installed, so callers can skip this
    step gracefully.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "DistilBERT comparison requires 'transformers' and 'torch'. "
            "Install with: pip install transformers torch"
        ) from exc

    clf = pipeline(
        "sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    out = df.copy()
    texts = out[text_column].astype(str).tolist()
    # Truncate to DistilBERT's 512-token limit at the character level
    # as a cheap safeguard before the tokenizer truncates properly.
    texts = [t[:2000] for t in texts]

    labels, scores = [], []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        preds = clf(batch, truncation=True)
        labels.extend([p["label"].lower() for p in preds])
        scores.extend([p["score"] for p in preds])

    out["sentiment_bert"] = labels
    out["sentiment_bert_score"] = scores
    return out
