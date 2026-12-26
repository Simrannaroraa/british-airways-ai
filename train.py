"""
train.py
========
Reproducible training & artifact-generation script for the British Airways
Customer Satisfaction Prediction System.

Mirrors `notebooks/02_Preprocessing.ipynb` and `notebooks/03_Model_Training.ipynb`:
1. Reads `data/british_airways_reviews.csv` (or `data/processed_reviews.csv` if raw is absent).
2. Cleans review text, adds length features, and computes VADER sentiment.
3. Derives proxy `satisfaction` labels (`Satisfied`, `Neutral`, `Dissatisfied`)
   from VADER compound sentiment (documented design decision).
4. Saves `data/processed_reviews.csv`.
5. Trains Logistic Regression, Random Forest, Gradient Boosting, and XGBoost
   (if installed) on TF-IDF (max_features=5000, ngram_range=(1, 2), min_df=2) +
   numeric length features (`review_length`, `word_count`, `title_length`).
6. Selects the best model by Macro F1 on a stratified 80/20 test split
   (random_state=42) and saves:
   - `models/trained_model.pkl`
   - `models/tfidf_vectorizer.pkl`
   - `models/label_encoder.pkl`
   - `models/model_metadata.json`

Usage:
    python3 train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.features import NUMERIC_FEATURE_COLUMNS, add_length_features, build_tfidf_features, combine_features
from utils.model_utils import evaluate_model, metrics_to_row, save_artifacts
from utils.preprocessing import preprocess_dataframe
from utils.sentiment import add_vader_sentiment

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def prepare_dataset() -> pd.DataFrame:
    raw_path = DATA_DIR / "british_airways_reviews.csv"
    processed_path = DATA_DIR / "processed_reviews.csv"

    if raw_path.exists():
        print(f"Loading raw dataset from {raw_path}...")
        df = pd.read_csv(raw_path)
        unnamed_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)

        # Normalize expected column names if needed
        if "reviews" not in df.columns:
            for candidate in ("review", "review_text", "text", "content", "body"):
                if candidate in df.columns:
                    df = df.rename(columns={candidate: "reviews"})
                    break
        if "title" not in df.columns:
            df["title"] = ""

        df = df.dropna(subset=["reviews"]).drop_duplicates(subset=["reviews"]).reset_index(drop=True)
        df["title"] = df["title"].fillna("").astype(str)

        df = preprocess_dataframe(df, text_column="reviews", output_column="clean_review")
        df = df[df["clean_review"].str.strip() != ""].reset_index(drop=True)
        df = add_length_features(df, text_column="reviews", title_column="title")
        df = add_vader_sentiment(df, text_column="reviews")

        label_map = {"positive": "Satisfied", "neutral": "Neutral", "negative": "Dissatisfied"}
        df["satisfaction"] = df["sentiment"].map(label_map)

        output_cols = [
            "title",
            "reviews",
            "clean_review",
            "sentiment",
            "sentiment_score",
            "review_length",
            "word_count",
            "title_length",
            "satisfaction",
        ]
        df = df[output_cols]
        df.to_csv(processed_path, index=False)
        print(f"Saved {len(df)} processed rows to {processed_path}")
        return df

    if processed_path.exists():
        print(f"Loading existing processed dataset from {processed_path}...")
        df = pd.read_csv(processed_path)
        df["clean_review"] = df["clean_review"].fillna("")
        df["title"] = df.get("title", pd.Series([""] * len(df))).fillna("").astype(str)
        return df

    raise FileNotFoundError(
        f"Dataset not found. Place `british_airways_reviews.csv` in `{DATA_DIR}` and re-run `python3 train.py`."
    )


def train_and_save() -> None:
    df = prepare_dataset()

    tfidf_matrix, tfidf_vectorizer = build_tfidf_features(
        df["clean_review"], max_features=5000, ngram_range=(1, 2)
    )
    X = combine_features(tfidf_matrix, df, numeric_columns=NUMERIC_FEATURE_COLUMNS)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["satisfaction"])
    class_names = list(label_encoder.classes_)
    class_labels = list(range(len(class_names)))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1
        )

    results = {}
    rows = []
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        metrics = evaluate_model(model, X_test, y_test, class_labels)
        results[name] = metrics
        rows.append(metrics_to_row(name, metrics))

    comparison_df = pd.DataFrame(rows).set_index("model").sort_values("f1_macro", ascending=False)
    print("\nModel Comparison (sorted by Macro F1):")
    print(comparison_df.round(4))

    best_model_name = str(comparison_df.index[0])
    best_model = trained_models[best_model_name]
    best_metrics = results[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_artifacts(best_model, tfidf_vectorizer, models_dir=MODELS_DIR)
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

    metadata = {
        "best_model_name": best_model_name,
        "target_column": "satisfaction",
        "classes": class_names,
        "numeric_feature_columns": NUMERIC_FEATURE_COLUMNS,
        "tfidf_max_features": 5000,
        "tfidf_ngram_range": [1, 2],
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "total_reviews": int(len(df)),
        "test_accuracy": float(best_metrics["accuracy"]),
        "test_f1_macro": float(best_metrics["f1_macro"]),
        "test_precision_macro": float(best_metrics["precision_macro"]),
        "test_recall_macro": float(best_metrics["recall_macro"]),
        "test_roc_auc_macro": (
            None if pd.isna(best_metrics["roc_auc_macro"]) else float(best_metrics["roc_auc_macro"])
        ),
        "all_models": comparison_df.reset_index().to_dict(orient="records"),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved best model ({best_model_name}) and metadata to {MODELS_DIR}/")


if __name__ == "__main__":
    train_and_save()
