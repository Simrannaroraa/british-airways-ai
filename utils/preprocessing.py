"""
preprocessing.py
=================
Reusable text-cleaning utilities for the British Airways review dataset.

The main entry point is `clean_text`, which applies the full cleaning
pipeline (HTML/URL/emoji/number stripping, punctuation removal,
lowercasing, stopword removal, tokenization and lemmatization) to a
single review string. `preprocess_dataframe` applies this to an entire
DataFrame column and stores the result in a new `clean_review` column.
"""

from __future__ import annotations

import re
import string
from typing import List

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK corpora are available (no-op if already downloaded).
for _pkg in ["stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]:
    _subdir = "corpora" if _pkg not in ("punkt", "punkt_tab") else "tokenizers"
    try:
        nltk.data.find(f"{_subdir}/{_pkg}")
    except LookupError:
        try:
            nltk.data.find(f"{_subdir}/{_pkg}.zip")
        except LookupError:
            nltk.download(_pkg, quiet=True)

_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()

_HTML_TAG_RE = re.compile(r"<.*?>")
_URL_RE = re.compile(r"http\S+|www\.\S+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "\U0001FA70-\U0001FAFF"
    "]+",
    flags=re.UNICODE,
)
_NUMBER_RE = re.compile(r"\d+")
_MULTISPACE_RE = re.compile(r"\s+")
_NBSP_RE = re.compile(r"\xa0")


def remove_html(text: str) -> str:
    """Strip HTML tags from a string."""
    return _HTML_TAG_RE.sub(" ", text)


def remove_urls(text: str) -> str:
    """Strip URLs from a string."""
    return _URL_RE.sub(" ", text)


def remove_emojis(text: str) -> str:
    """Strip emoji characters from a string."""
    return _EMOJI_RE.sub(" ", text)


def remove_numbers(text: str) -> str:
    """Strip standalone digit sequences from a string."""
    return _NUMBER_RE.sub(" ", text)


def remove_punctuation(text: str) -> str:
    """Strip punctuation from a string."""
    return text.translate(str.maketrans("", "", string.punctuation))


def tokenize(text: str) -> List[str]:
    """Tokenize a string into a list of word tokens."""
    return word_tokenize(text)


def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove English stopwords from a token list."""
    return [tok for tok in tokens if tok not in _STOPWORDS]


def lemmatize(tokens: List[str]) -> List[str]:
    """Lemmatize a list of tokens."""
    return [_LEMMATIZER.lemmatize(tok) for tok in tokens]


def clean_text(text: str) -> str:
    """
    Apply the full cleaning pipeline to a single piece of text:
    lowercase -> remove HTML -> remove URLs -> remove emojis ->
    remove numbers -> remove punctuation -> tokenize -> remove
    stopwords -> lemmatize -> rejoin.

    Parameters
    ----------
    text : str
        Raw review text.

    Returns
    -------
    str
        Cleaned, lemmatized text ready for vectorization.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = _NBSP_RE.sub(" ", text)
    text = text.lower()
    text = remove_html(text)
    text = remove_urls(text)
    text = remove_emojis(text)
    text = remove_numbers(text)
    text = remove_punctuation(text)
    text = _MULTISPACE_RE.sub(" ", text).strip()

    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    # Drop leftover single-character tokens (noise from stripped punctuation)
    tokens = [t for t in tokens if len(t) > 1]

    return " ".join(tokens)


def preprocess_dataframe(
    df: pd.DataFrame, text_column: str, output_column: str = "clean_review"
) -> pd.DataFrame:
    """
    Apply `clean_text` to every row of `text_column` in `df`, storing the
    result in `output_column`. Returns a new DataFrame (does not mutate
    the input in place).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    text_column : str
        Name of the column containing raw review text.
    output_column : str
        Name of the column to store cleaned text in.

    Returns
    -------
    pd.DataFrame
        Copy of `df` with the new cleaned-text column added.
    """
    out = df.copy()
    out[output_column] = out[text_column].astype(str).apply(clean_text)
    return out
