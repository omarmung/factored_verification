from __future__ import annotations

import re

from .schemas import FaveExample, Paper, SentenceClaim
from .text_utils import split_sentences

# Citation format enforced in the generation prompt: [P1], [P2], ..., [P8]
_CITATION_RE = re.compile(r"\[P(\d+)\]")


def extract_citations(sentence: str) -> list[str]:
    """Return citation labels like ['P1', 'P3'] from a sentence."""
    return [f"P{m.group(1)}" for m in _CITATION_RE.finditer(sentence)]


def resolve_citations_to_paper_ids(citations: list[str], papers: list[Paper]) -> list[str]:
    """Map P1..P8 labels to actual paper_ids (1-indexed, matching prompt ordering)."""
    resolved = []
    for c in citations:
        try:
            idx = int(c[1:]) - 1
        except ValueError:
            continue
        if 0 <= idx < len(papers):
            resolved.append(papers[idx].paper_id)
    return resolved


def sentence_claims_from_summary(example: FaveExample, summary_text: str) -> list[SentenceClaim]:
    sentences = split_sentences(summary_text)
    claims = []
    for i, sent in enumerate(sentences):
        cites = extract_citations(sent)
        paper_ids = resolve_citations_to_paper_ids(cites, example.papers)
        claims.append(
            SentenceClaim(
                example_id=example.example_id,
                sentence_id=f"{example.example_id}_s{i:03d}",
                sentence_text=sent,
                cited_paper_ids=paper_ids,
            )
        )
    return claims
