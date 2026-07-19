"""
model_utils.py
===============
Model training, evaluation and persistence helpers shared by the
training notebook and the backend inference service.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import numpy as np


def evaluate_model(model, X_test, y_test, class_labels) -> Dict[str, Any]:
    """
    Compute a standard classification metric bundle for a fitted model.

    Returns a dict with accuracy, precision, recall, f1 (macro-averaged
    to be robust to class imbalance), the confusion matrix, the full
    classification report (as text), and macro ROC-AUC (one-vs-rest)
    when the model supports predict_proba.
    """
    y_pred = model.predict(X_test)

    metrics: Dict[str, Any] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=class_labels),
        "classification_report": classification_report(
            y_test, y_pred, labels=class_labels, zero_division=0
        ),
    }

    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
            y_test_bin = label_binarize(y_test, classes=class_labels)
            if y_test_bin.shape[1] == 1:
                # binary edge case
                metrics["roc_auc_macro"] = roc_auc_score(y_test_bin, y_proba[:, 1])
            else:
                metrics["roc_auc_macro"] = roc_auc_score(
                    y_test_bin, y_proba, average="macro", multi_class="ovr"
                )
        except Exception:
            metrics["roc_auc_macro"] = np.nan
    else:
        metrics["roc_auc_macro"] = np.nan

    return metrics


def metrics_to_row(name: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a metrics dict into a single comparison-table row."""
    return {
        "model": name,
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "roc_auc_macro": metrics["roc_auc_macro"],
    }


def save_artifacts(
    model,
    vectorizer,
    models_dir: str | Path,
    model_filename: str = "trained_model.pkl",
    vectorizer_filename: str = "tfidf_vectorizer.pkl",
) -> None:
    """Persist the trained model and TF-IDF vectorizer with joblib."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / model_filename)
    joblib.dump(vectorizer, models_dir / vectorizer_filename)


def load_artifacts(
    models_dir: str | Path,
    model_filename: str = "trained_model.pkl",
    vectorizer_filename: str = "tfidf_vectorizer.pkl",
):
    """Load a previously saved model + vectorizer pair."""
    models_dir = Path(models_dir)
    model = joblib.load(models_dir / model_filename)
    vectorizer = joblib.load(models_dir / vectorizer_filename)
    return model, vectorizer
