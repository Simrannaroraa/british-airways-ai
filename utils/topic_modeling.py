"""
topic_modeling.py
===================
LDA-based topic modeling utilities for surfacing recurring themes in
customer reviews (used primarily on negative/dissatisfied reviews to
power the recommendation engine).

Why LDA (gensim) instead of BERTopic here: BERTopic's default pipeline
downloads a sentence-transformer embedding model from the Hugging Face
Hub at runtime. That network dependency isn't available in every
deployment environment (e.g. network-restricted sandboxes/CI runners).
LDA is fully self-contained -- it only needs the tokenized corpus -- so
it's used as the default, reproducible-anywhere path. `train_bertopic`
below is provided as a documented drop-in alternative for environments
that do have Hugging Face access; it mirrors the same interface
(`get_topic_keywords`, dominant-topic assignment) so recommendation code
built against LDA can be swapped over with minimal changes.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel


def build_corpus(tokenized_docs: List[List[str]]):
    """
    Build a gensim Dictionary and bag-of-words corpus from a list of
    already-tokenized documents (e.g. `clean_review.split()` per row).

    Filters extreme terms: drops tokens appearing in fewer than 3
    documents or more than 50% of documents, to reduce noise dominated
    by either rare typos or ubiquitous airline-generic words.
    """
    dictionary = corpora.Dictionary(tokenized_docs)
    dictionary.filter_extremes(no_below=3, no_above=0.5)
    corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
    return dictionary, corpus


def compute_coherence_scores(
    tokenized_docs: List[List[str]],
    dictionary,
    corpus,
    topic_range: range = range(3, 11),
    random_state: int = 42,
) -> List[Tuple[int, float, LdaModel]]:
    """
    Train an LDA model for each candidate number of topics in
    `topic_range` and score each with c_v coherence (higher = more
    interpretable, semantically coherent topics). Used to pick the
    number of topics objectively rather than guessing.

    Returns a list of (num_topics, coherence_score, model) tuples.
    """
    results = []
    for k in topic_range:
        model = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=random_state,
            passes=10,
            alpha="auto",
            eta="auto",
        )
        coherence_model = CoherenceModel(
            model=model, texts=tokenized_docs, dictionary=dictionary, coherence="c_v"
        )
        score = coherence_model.get_coherence()
        results.append((k, score, model))
    return results


def get_topic_keywords(model: LdaModel, num_words: int = 10) -> Dict[int, List[str]]:
    """Return {topic_id: [top keywords]} for a trained LDA model."""
    topics = {}
    for topic_id in range(model.num_topics):
        terms = model.show_topic(topic_id, topn=num_words)
        topics[topic_id] = [term for term, _weight in terms]
    return topics


def assign_dominant_topic(
    model: LdaModel, dictionary, tokenized_doc: List[str]
) -> Tuple[int, float]:
    """
    Assign the single dominant topic (highest-probability) to one
    tokenized document. Returns (topic_id, probability). Returns
    (-1, 0.0) if the document produces an empty bag-of-words (e.g. all
    tokens were filtered out of the dictionary).
    """
    bow = dictionary.doc2bow(tokenized_doc)
    if not bow:
        return -1, 0.0
    topic_probs = model.get_document_topics(bow)
    if not topic_probs:
        return -1, 0.0
    dominant = max(topic_probs, key=lambda x: x[1])
    return dominant


def add_dominant_topics(
    df: pd.DataFrame, model: LdaModel, dictionary, text_column: str = "clean_review"
) -> pd.DataFrame:
    """Add `dominant_topic` and `topic_probability` columns to `df`."""
    out = df.copy()
    tokenized = out[text_column].fillna("").astype(str).str.split()
    assignments = tokenized.apply(lambda toks: assign_dominant_topic(model, dictionary, toks))
    out["dominant_topic"] = assignments.apply(lambda x: x[0])
    out["topic_probability"] = assignments.apply(lambda x: x[1])
    return out


def train_bertopic(tokenized_docs_raw_text: List[str]):
    """
    Documented alternative path using BERTopic, for environments with
    Hugging Face Hub access (this project's default sandbox does not
    have that access, so this function is not exercised in the shipped
    notebook -- it mirrors the LDA interface so it can be swapped in).

    Usage (in an environment with internet access to huggingface.co):

        from bertopic import BERTopic
        topic_model = BERTopic(embedding_model="all-MiniLM-L6-v2", verbose=True)
        topics, probs = topic_model.fit_transform(tokenized_docs_raw_text)
        topic_model.get_topic_info()          # topic sizes + top words
        topic_model.get_topic(0)              # keywords for topic 0

    Requires: pip install bertopic sentence-transformers
    """
    raise NotImplementedError(
        "BERTopic requires Hugging Face Hub access to download the embedding "
        "model, which isn't available in this environment. See the docstring "
        "for the equivalent code to run in an environment that has internet "
        "access to huggingface.co."
    )
