# AI-Powered British Airways Customer Satisfaction Dashboard

An end-to-end NLP and Machine Learning analytics platform for analyzing British Airways passenger reviews, predicting customer satisfaction, scoring VADER sentiment, surfacing complaint themes via LDA topic modeling, and generating actionable operational recommendations.

---

## Key Features

- **Executive Main Dashboard**: KPIs (total reviews, satisfied/neutral/dissatisfied percentages, mean VADER sentiment score, top complaint theme), interactive Plotly charts, and dataset filters.
- **AI Customer Review Analyzer**: Single-review prediction using the trained TF-IDF + length-feature classifier, class probability breakdown, separate VADER sentiment scoring, LDA topic detection, and rule-based operational recommendations.
- **Batch Review Analysis**: Upload any CSV, auto-detect the review text column, validate rows, run batch predictions + VADER + LDA, view summary charts, and download enriched results as CSV.
- **Sentiment Analysis**: Dedicated VADER polarity breakdown, compound score distribution with threshold markers (`-0.05` / `+0.05`), and most positive/negative reviews.
- **Topic Modelling & Complaint Analysis**: Gensim LDA (`k=4`) across dissatisfied reviews with topic counts, top keywords, representative reviews, and suggested operational actions:
  - Customer Service & Broken Promises
  - Flight Delays, Cancellations & Baggage
  - Business Class Boarding & Onboard Experience
  - Cabin Crew, Seating & Food Service
- **Recommendations & Business Insights**: Prioritized, deterministic rule-based operational playbook driven by observed topic and sentiment counts (explicitly separated from generative AI).
- **Review Explorer**: Searchable, filterable review table with CSV export.
- **Model Information**: Full pipeline architecture, benchmark metrics (80.00% Accuracy, 0.5375 Macro F1 on 260 test reviews), and transparent documentation of proxy-label limitations.

---

## Project Structure

```text
british-airways-ai-main/
├── streamlit_app.py              # Main Streamlit Cloud entry point
├── train.py                      # Reproducible preprocessing & model training script
├── requirements.txt              # Deployment-ready Python dependencies
├── .streamlit/config.toml        # British Airways navy/white/red theme
├── app_pages/                    # Modular Streamlit page views & styling
│   ├── dashboard.py
│   ├── analyzer.py
│   ├── batch.py
│   ├── sentiment_page.py
│   ├── topics_page.py
│   ├── recommendations_page.py
│   ├── explorer.py
│   ├── model_info.py
│   └── styles.py
├── utils/                        # Shared NLP, feature, model, and inference utilities
│   ├── preprocessing.py
│   ├── sentiment.py
│   ├── features.py
│   ├── model_utils.py
│   ├── topic_modeling.py
│   └── inference.py
├── backend/main.py               # Optional FastAPI + Mangum AWS Lambda service
├── lambda.py                     # Standalone AWS Lambda handler reference
├── data/                         # Dataset CSVs (british_airways_reviews.csv, processed_reviews.csv)
├── models/                       # Trained ML, TF-IDF, LabelEncoder, and LDA artifacts
└── notebooks/                    # Exploratory, preprocessing, training, and topic notebooks
```

---

## Local Setup & Running

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data & Train Model Artifacts

Place `british_airways_reviews.csv` inside `data/` (if not already present), then run:

```bash
python3 train.py
```

This generates `data/processed_reviews.csv` and saves `models/trained_model.pkl`, `models/tfidf_vectorizer.pkl`, `models/label_encoder.pkl`, and `models/model_metadata.json`.

### 3. Launch the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

### Optional: Run the FastAPI Service

```bash
uvicorn backend.main:app --reload --port 8000
```

---

## Deploying to Streamlit Community Cloud

1. Ensure `data/processed_reviews.csv` and the trained artifacts in `models/` (`trained_model.pkl`, `tfidf_vectorizer.pkl`, `label_encoder.pkl`, `model_metadata.json`, `topic_recommendations.json`, `lda_model.gensim*`, `lda_dictionary.gensim`) are committed to your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository (`Simrannaroraa/british-airways-ai`), branch (`main`), and set **Main file path** to `streamlit_app.py`.
4. Under **Advanced settings**, select Python `3.11` or `3.12` (recommended for full `gensim` wheel support).
5. Click **Deploy**.

---

## Model & Methodology Limitations

- **Proxy Satisfaction Labels**: The source dataset contains only free-text review titles and bodies (no star ratings). Satisfaction labels (`Satisfied`, `Neutral`, `Dissatisfied`) are derived from VADER compound sentiment thresholds (`>= 0.05`, `<= -0.05`).
- **No Label Leakage**: VADER `sentiment_score` is excluded from classifier input features; the classifier learns solely from TF-IDF n-grams and review length metadata.
- **Neutral Class Imbalance**: Only 19 of 1,300 reviews (1.5%) fall in the `Neutral` band (4 in the 260-review test split), which constrains Macro F1 (`0.5375`) despite `80.00%` overall accuracy.
