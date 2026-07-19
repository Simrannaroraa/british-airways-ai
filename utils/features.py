"""
features.py
============
Feature-engineering utilities: TF-IDF vectorization plus numeric
feature assembly (sentiment score, review length, word count, etc.).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


# NOTE: `sentiment_score` is deliberately excluded from the default feature set.
# In this project the `satisfaction` target is *derived* by thresholding
# `sentiment_score` (see 02_Preprocessing.ipynb), so including it as a predictive
# feature would leak the label directly into the inputs (the model could just
# learn the threshold rule instead of learning anything from the review text).
# Only length-based metadata is used as numeric signal alongside TF-IDF.
NUMERIC_FEATURE_COLUMNS = [
    "review_length",
    "word_count",
    "title_length",
]


def add_length_features(
    df: pd.DataFrame, text_column: str = "reviews", title_column: str | None = "title"
) -> pd.DataFrame:
    """Add `review_length` (character count) and `word_count` columns,
    and `title_length` if a title column is present."""
    out = df.copy()
    out["review_length"] = out[text_column].astype(str).str.len()
    out["word_count"] = out[text_column].astype(str).str.split().apply(len)
    if title_column and title_column in out.columns:
        out["title_length"] = out[title_column].astype(str).str.len()
    else:
        out["title_length"] = 0
    return out


def build_tfidf_features(
    clean_text_series: pd.Series,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
    vectorizer: TfidfVectorizer | None = None,
) -> Tuple[csr_matrix, TfidfVectorizer]:
    """
    Fit (or reuse) a TF-IDF vectorizer on cleaned review text.

    Parameters
    ----------
    clean_text_series : pd.Series
        Series of already-cleaned review strings.
    max_features : int
        Vocabulary cap for the vectorizer.
    ngram_range : Tuple[int, int]
        n-gram range, e.g. (1, 2) for unigrams + bigrams.
    vectorizer : TfidfVectorizer | None
        If provided, this fitted vectorizer is reused (`.transform` only,
        e.g. at inference time). Otherwise a new vectorizer is fit.

    Returns
    -------
    (matrix, vectorizer)
    """
    texts = clean_text_series.fillna("").astype(str)

    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
        )
        matrix = vectorizer.fit_transform(texts)
    else:
        matrix = vectorizer.transform(texts)

    return matrix, vectorizer


def combine_features(
    tfidf_matrix: csr_matrix,
    numeric_df: pd.DataFrame,
    numeric_columns: List[str] = NUMERIC_FEATURE_COLUMNS,
) -> csr_matrix:
    """
    Combine a sparse TF-IDF matrix with dense numeric features into a
    single sparse feature matrix suitable for scikit-learn estimators.
    Numeric columns are min-max free (models used here are tree- or
    linear-based and TF-IDF already dominates dimensionality; scaling
    is applied separately for Logistic Regression in the training
    notebook where needed).
    """
    numeric_values = numeric_df[numeric_columns].fillna(0).to_numpy(dtype=float)
    numeric_sparse = csr_matrix(numeric_values)
    return hstack([tfidf_matrix, numeric_sparse]).tocsr()
