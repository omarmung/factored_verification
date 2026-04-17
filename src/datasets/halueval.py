from __future__ import annotations

import json
import random
from pathlib import Path

from ..schemas import HaluEvalItem
from ..settings import settings


def load_halueval(path: str | Path | None = None) -> list[HaluEvalItem]:
    p = Path(path) if path else settings.data_raw / "halueval_summarization.json"
    raw = json.loads(p.read_text())
    items = []
    for i, row in enumerate(raw):
        doc = row.get("document") or row.get("source") or row.get("doc", "")
        summary = row.get("summary") or row.get("generated_summary") or ""
        hal = str(row.get("hallucination") or row.get("label") or "no").lower()
        label = "hallucinated" if hal in ("yes", "hallucinated", "1", "true") else "faithful"
        items.append(HaluEvalItem(
            item_id=str(row.get("id", i)),
            document=doc,
            summary_text=summary,
            label=label,
        ))
    return items


def make_halueval_splits(
    items: list[HaluEvalItem],
    seed: int = settings.halueval_seed,
) -> tuple[list[HaluEvalItem], list[HaluEvalItem]]:
    """Return (train_items, test_items) using the 5%/20% fractions from the paper."""
    rng = random.Random(seed)
    shuffled = items[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_n = max(1, int(n * settings.halueval_train_fraction))
    test_n = max(1, int(n * settings.halueval_test_fraction))
    return shuffled[:train_n], shuffled[train_n : train_n + test_n]
