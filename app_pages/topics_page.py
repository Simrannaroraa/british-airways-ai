"""
app_pages/topics_page.py
========================
Topic Modelling & Complaint Analysis using the existing gensim LDA model
and topic_recommendations.json mapping.
"""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.styles import BA_NAVY, BA_RED, render_page_header
from utils.topic_modeling import get_topic_keywords


def render(
    df: pd.DataFrame | None,
    lda_model,
    lda_dictionary,
    topic_recommendations: dict,
) -> None:
    render_page_header(
        "Topic Modelling & Complaint Analysis",
        "Latent Dirichlet Allocation (LDA, k=4) trained on dissatisfied British Airways reviews to surface recurring operational complaint themes.",
    )

    if lda_model is None or lda_dictionary is None:
        st.error("LDA artifacts (`models/lda_model.gensim` / `lda_dictionary.gensim`) could not be loaded.")
        return

    keywords_map = get_topic_keywords(lda_model, num_words=12)

    # Calculate counts on dissatisfied reviews (matching notebook 04)
    if df is not None and not df.empty:
        neg_df = df[df["satisfaction"] == "Dissatisfied"].copy()
    else:
        neg_df = pd.DataFrame()

    topic_rows = []
    for tid in range(lda_model.num_topics):
        entry = topic_recommendations.get(str(tid), {})
        label = entry.get("label", f"Topic {tid}")
        action = entry.get("action", "")
        kws = keywords_map.get(tid, entry.get("top_keywords", []))
        count = int((neg_df["dominant_topic"] == tid).sum()) if not neg_df.empty else 0
        topic_rows.append(
            {
                "topic_id": tid,
                "label": label,
                "count": count,
                "keywords": kws,
                "action": action,
            }
        )

    summary_df = pd.DataFrame(topic_rows)

    if not neg_df.empty:
        fig = px.bar(
            summary_df.sort_values("count"),
            x="count",
            y="label",
            orientation="h",
            text="count",
            color_discrete_sequence=[BA_RED],
            title=f"Dissatisfied Reviews per LDA Topic (n={len(neg_df):,} negative reviews)",
            labels={"count": "Number of Reviews", "label": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=340, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Identified Complaint Categories & Keywords")
    for row in topic_rows:
        tid = row["topic_id"]
        pills = "".join(f"<span class='ba-keyword-pill'>{html.escape(w)}</span>" for w in row["keywords"])
        count_txt = f"{row['count']:,} dissatisfied reviews" if not neg_df.empty else "Dataset not loaded"

        st.markdown(
            f"""
            <div class="ba-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                    <div style="font-size:1.05rem;font-weight:700;color:{BA_NAVY};">
                        Topic {tid}: {html.escape(row['label'])}
                    </div>
                    <div style="font-size:0.85rem;font-weight:600;color:{BA_RED};">{count_txt}</div>
                </div>
                <div style="margin:0.55rem 0;">{pills}</div>
                <div style="font-size:0.9rem;color:#334155;">
                    <b>Suggested Operational Action:</b> {html.escape(row['action'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not neg_df.empty:
            rep = neg_df[neg_df["dominant_topic"] == tid].nlargest(2, "topic_probability")
            if not rep.empty:
                with st.expander(f"Representative reviews for {row['label']}"):
                    for _, r in rep.iterrows():
                        st.markdown(
                            f"**{r['title']}** *(Topic probability: {r['topic_probability']:.2%}, "
                            f"VADER: {r['sentiment_score']:+.3f})*"
                        )
                        st.write(r["reviews"][:500] + ("..." if len(str(r["reviews"])) > 500 else ""))
                        st.divider()
