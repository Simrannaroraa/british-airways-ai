"""
app_pages/recommendations_page.py
===================================
Recommendations & Business Insights derived from actual LDA topic counts
and VADER sentiment results, clearly distinguishing rule-based logic from
generative AI.
"""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from app_pages.styles import BA_BLUE, BA_NAVY, BA_RED, render_page_header


OPERATIONAL_PLAYBOOK = {
    "Flight Delays, Cancellations & Baggage": {
        "department": "Flight Operations & Ground Handling (Heathrow)",
        "steps": [
            "Audit on-time departure/arrival performance and disruption communication protocols at London Heathrow.",
            "Implement proactive SMS/app rebooking and delay notifications before passengers reach the gate.",
            "Review baggage transfer and lost-luggage tracking SLAs to reduce post-flight escalations.",
        ],
    },
    "Customer Service & Broken Promises": {
        "department": "Customer Relations & Contact Centers",
        "steps": [
            "Audit escalated cases where passengers report unfulfilled commitments ('told', 'would') or conflicting information.",
            "Empower frontline and contact-center agents with clear compensation and rebooking authority.",
            "Track resolution turnaround times for dissatisfied customer tickets.",
        ],
    },
    "Cabin Crew, Seating & Food Service": {
        "department": "Inflight Experience & Catering",
        "steps": [
            "Share specific route-level cabin service feedback with cabin crew training teams.",
            "Review seat maintenance schedules and cabin cleanliness inspections between turnarounds.",
            "Evaluate inflight meal quality and portion consistency across long-haul and short-haul cabins.",
        ],
    },
    "Business Class Boarding & Onboard Experience": {
        "department": "Premium Cabin & Lounge Operations",
        "steps": [
            "Audit priority boarding enforcement at busy gates to protect premium passenger expectations.",
            "Review Club World / Club Europe seat hardware reliability and onboard dining service standards.",
            "Collect targeted post-flight feedback from business-class passengers on high-frequency routes.",
        ],
    },
}


def render(df: pd.DataFrame | None, topic_recommendations: dict) -> None:
    render_page_header(
        "Recommendations & Business Insights",
        "Rule-based operational recommendations prioritized directly from observed sentiment scores and LDA complaint topic frequencies.",
    )

    st.info(
        "**Methodology Transparency (Rule-Based vs. Generative AI):** All recommendations on this page are "
        "**deterministic and rule-based**, triggered by actual VADER sentiment counts and gensim LDA topic assignments. "
        "No generative AI / LLM API is called at runtime."
    )

    if df is None or df.empty:
        st.error("Dataset not loaded. Place `british_airways_reviews.csv` or `processed_reviews.csv` in `data/`.")
        return

    neg_df = df[df["satisfaction"] == "Dissatisfied"].copy()
    total_neg = len(neg_df)
    pos_pct = (df["satisfaction"] == "Satisfied").mean() * 100
    neg_pct = (df["satisfaction"] == "Dissatisfied").mean() * 100

    st.markdown("### Strategic Priority Matrix (Data-Driven)")
    if neg_df.empty:
        st.success("No dissatisfied reviews found in the loaded dataset.")
        return

    topic_counts = neg_df["topic_label"].value_counts()
    for rank, (theme, count) in enumerate(topic_counts.items(), start=1):
        share = (count / total_neg) * 100 if total_neg else 0.0
        avg_vader = neg_df.loc[neg_df["topic_label"] == theme, "sentiment_score"].mean()
        playbook = OPERATIONAL_PLAYBOOK.get(theme)

        priority_label = "P1 — High Impact" if rank <= 2 else "P2 — Targeted Improvement"
        border_color = BA_RED if rank <= 2 else BA_BLUE

        steps_html = ""
        dept = "Customer Experience"
        if playbook:
            dept = playbook["department"]
            steps_html = "".join(f"<li>{html.escape(s)}</li>" for s in playbook["steps"])
        else:
            rec_action = "Review manually for recurring operational issues."
            for v in topic_recommendations.values():
                if isinstance(v, dict) and v.get("label") == theme:
                    rec_action = v.get("action", rec_action)
                    break
            steps_html = f"<li>{html.escape(rec_action)}</li>"

        st.markdown(
            f"""
            <div class="ba-card" style="border-left: 5px solid {border_color};">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">
                    <div style="font-size:1.05rem;font-weight:700;color:{BA_NAVY};">
                        #{rank} {html.escape(theme)}
                    </div>
                    <div style="font-size:0.85rem;font-weight:700;color:{border_color};">
                        {priority_label} &bull; {count:,} reviews ({share:.1f}% of complaints)
                    </div>
                </div>
                <div style="font-size:0.85rem;color:#64748B;margin:0.25rem 0 0.6rem 0;">
                    Owner: <b>{html.escape(dept)}</b> &bull; Mean VADER Compound Score: <b>{avg_vader:+.3f}</b>
                </div>
                <ul style="margin:0;padding-left:1.2rem;color:#334155;font-size:0.92rem;line-height:1.55;">
                    {steps_html}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Positive Experience Leverage")
    st.markdown(
        f"""
        <div class="ba-card" style="border-left: 5px solid #15803D;">
            <div class="ba-card-title" style="color:#15803D;">Advocacy & Recognition Opportunity</div>
            <b>{pos_pct:.1f}%</b> of analyzed passengers are classified as <b>Satisfied</b> (vs. <b>{neg_pct:.1f}%</b> Dissatisfied).
            High-scoring positive reviews (VADER &ge; +0.80) can be routed to marketing for verified testimonials
            and to crew recognition programs.
        </div>
        """,
        unsafe_allow_html=True,
    )
