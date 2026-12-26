"""
app_pages/model_info.py
=======================
Model Information page detailing model architecture, feature extraction,
reported evaluation metrics, model comparison, and transparent limitations.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import BA_BLUE, BA_NAVY, BA_RED, render_kpi_card, render_page_header


# Reported evaluation results from notebooks/03_Model_Training.ipynb (260-review stratified test split)
REPORTED_COMPARISON = [
    {"Model": "Logistic Regression", "Accuracy": 0.8000, "Precision (Macro)": 0.5340, "Recall (Macro)": 0.5418, "Macro F1": 0.5375},
    {"Model": "XGBoost", "Accuracy": 0.7885, "Precision (Macro)": 0.5265, "Recall (Macro)": 0.5340, "Macro F1": 0.5296},
    {"Model": "Random Forest", "Accuracy": 0.7769, "Precision (Macro)": 0.5195, "Recall (Macro)": 0.5263, "Macro F1": 0.5217},
    {"Model": "Gradient Boosting", "Accuracy": 0.7615, "Precision (Macro)": 0.5141, "Recall (Macro)": 0.5158, "Macro F1": 0.5145},
]


def render(metadata: dict) -> None:
    render_page_header(
        "Model Information & Evaluation",
        "Architecture, feature engineering, benchmark metrics, and methodological limitations of the satisfaction prediction pipeline.",
    )

    model_name = metadata.get("best_model_name", "Logistic Regression")
    acc = metadata.get("test_accuracy", 0.8000)
    f1 = metadata.get("test_f1_macro", 0.5375)
    test_size = metadata.get("test_size", 260)
    total_reviews = metadata.get("total_reviews", 1300)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Model", model_name, "Multiclass Linear Classifier", accent="blue")
    with k2:
        render_kpi_card("Test Accuracy", f"{acc*100:.2f}%", f"Evaluated on {test_size} reviews", accent="green")
    with k3:
        render_kpi_card("Macro F1 Score", f"{f1:.4f}", "Unweighted across 3 classes", accent="amber")
    with k4:
        render_kpi_card("Dataset Size", f"{total_reviews:,}", f"80/20 split ({total_reviews - test_size:,} train / {test_size} test)", accent="blue")

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="ba-card">
                <div class="ba-card-title">Pipeline & Feature Extraction</div>
                <ul style="margin:0;padding-left:1.2rem;color:#334155;font-size:0.92rem;line-height:1.6;">
                    <li><b>Model Type:</b> <code>LogisticRegression(max_iter=1000, class_weight="balanced")</code></li>
                    <li><b>Text Preprocessing:</b> HTML/URL/emoji/number removal, lowercasing, punctuation stripping, NLTK stopword removal, WordNet lemmatization.</li>
                    <li><b>Feature Extraction:</b> TF-IDF (<code>max_features=5000</code>, <code>ngram_range=(1, 2)</code>, <code>min_df=2</code>) combined with 3 length metadata features (<code>review_length</code>, <code>word_count</code>, <code>title_length</code>) = <b>5,003 features</b>.</li>
                    <li><b>Topic Model:</b> Gensim LDA (<code>num_topics=4</code>, coherence <code>c_v = 0.3648</code>) trained on dissatisfied reviews.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="ba-card" style="border-left: 4px solid {BA_RED};">
                <div class="ba-card-title" style="color:{BA_RED};">Important Model Limitations</div>
                <ul style="margin:0;padding-left:1.2rem;color:#334155;font-size:0.92rem;line-height:1.6;">
                    <li><b>Proxy Labels (No Ground-Truth Ratings):</b> The source dataset contains only review titles and text — no star ratings. Satisfaction labels (<code>Satisfied</code>, <code>Neutral</code>, <code>Dissatisfied</code>) are derived from VADER compound sentiment scores.</li>
                    <li><b>Not Real-World Ground Truth:</b> Reported accuracy (80.00%) measures how well the TF-IDF classifier reproduces VADER-derived labels from cleaned text, <b>not</b> independently verified customer satisfaction.</li>
                    <li><b>Leakage Prevention:</b> VADER <code>sentiment_score</code> is deliberately excluded from classifier inputs.</li>
                    <li><b>Neutral Class Imbalance:</b> Only 19 reviews (1.5%) in the 1,300-review dataset are Neutral (4 in the 260-review test set), which lowers Macro F1 (0.5375).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Model Comparison (260-Review Test Set)")
    st.caption(
        "Reported notebook benchmark (`notebooks/03_Model_Training.ipynb`: 80.00% Accuracy, 0.5375 Macro F1). "
        "Live artifact metrics from `models/model_metadata.json` are shown in the KPI cards above."
    )
    comp_df = pd.DataFrame(REPORTED_COMPARISON)
    st.dataframe(
        comp_df.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision (Macro)": "{:.4f}",
                "Recall (Macro)": "{:.4f}",
                "Macro F1": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    melted = comp_df.melt(id_vars="Model", value_vars=["Accuracy", "Macro F1"], var_name="Metric", value_name="Score")
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_map={"Accuracy": BA_NAVY, "Macro F1": BA_BLUE},
        text=melted["Score"].map(lambda x: f"{x:.3f}"),
        title="Classifier Benchmark: Accuracy vs. Macro F1",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.0], height=360, margin=dict(t=45, b=20, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)
