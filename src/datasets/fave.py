from __future__ import annotations

import json
from pathlib import Path

from ..schemas import FaveExample, Paper
from ..settings import settings


def load_fave_examples(path: str | Path | None = None) -> list[FaveExample]:
    """Load FAVE examples from a JSON file.

    Expected format: list of objects with keys:
      example_id, query, papers (list of {paper_id, title, abstract, reference})

    If paper_id is missing, falls back to P1..P8 based on list position.
    """
    p = Path(path) if path else settings.data_raw / "fave.json"
    raw = json.loads(p.read_text())
    examples = []
    for row in raw:
        papers = [
            Paper(
                paper_id=p_row.get("paper_id") or f"P{j + 1}",
                reference=p_row.get("reference", ""),
                title=p_row.get("title", ""),
                abstract=p_row.get("abstract", ""),
            )
            for j, p_row in enumerate(row["papers"])
        ]
        examples.append(FaveExample(
            example_id=str(row["example_id"]),
            query=row["query"],
            papers=papers,
        ))
    return examples
