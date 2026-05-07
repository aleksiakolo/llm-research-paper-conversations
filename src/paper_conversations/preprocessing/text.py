from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd


def normalize_whitespace(text: str) -> str:
    """Normalize repeated whitespace and strip leading/trailing spaces."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_text_column(series: pd.Series) -> pd.Series:
    """Normalize whitespace in a pandas text column."""
    return series.fillna("").astype(str).map(normalize_whitespace)


def sentence_tokenize(text: str) -> list[str]:
    """
    Lightweight sentence tokenizer.

    This avoids requiring nltk downloads and is sufficient for the current
    abstract-level preprocessing stage.
    """
    text = normalize_whitespace(text)
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def remove_irrelevant_abstract_markers(text: str) -> str:
    """
    Remove common abstract/header artifacts.

    Since Week 2 uses arXiv abstracts rather than full PDFs, there are no
    references or acknowledgments sections to remove yet. This function handles
    small artifacts that can appear in metadata text.
    """
    text = normalize_whitespace(text)
    text = re.sub(r"^abstract\s*[:\-]?\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def count_sentences(text: str) -> int:
    """Count approximate number of sentences in text."""
    return len(sentence_tokenize(text))


def keyword_count(text: str, keywords: Iterable[str]) -> int:
    """Count how many configured keywords appear in the text."""
    text_lower = normalize_whitespace(text).lower()
    return sum(1 for kw in keywords if kw.lower() in text_lower)
