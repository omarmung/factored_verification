from __future__ import annotations

import re


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, preserving citation markers like [P1] intact."""
    try:
        import nltk
        try:
            sents = nltk.sent_tokenize(text)
        except LookupError:
            nltk.download("punkt_tab", quiet=True)
            sents = nltk.sent_tokenize(text)
        return [s.strip() for s in sents if s.strip()]
    except ImportError:
        pass
    # Regex fallback: split on sentence-ending punctuation before a capital or citation
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z\[\(])', text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
