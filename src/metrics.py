from __future__ import annotations

from math import prod


def product_score(probs: list[float]) -> float:
    return prod(probs) if probs else 1.0


def choose_threshold(train_rows: list[dict]) -> float:
    """Find the p_summary threshold that maximises accuracy on the train split."""
    if not train_rows:
        return 0.5
    candidates = sorted({r["p_summary"] for r in train_rows})
    best_t, best_acc = 0.5, 0.0
    for t in candidates:
        correct = sum(
            1 for r in train_rows
            if (r["p_summary"] < t) == (r["label"] == "hallucinated")
        )
        acc = correct / len(train_rows)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def classify_summary(score: float, threshold: float) -> bool:
    """Return True if the summary is predicted hallucinated."""
    return score < threshold


# The paper found ~66% human agreement when the model said "unsupported",
# so the true hallucination rate ≈ (2/3) × detected rate.
HALLUCINATION_ADJUSTMENT = 2 / 3


def summarize_claim_checks(checks: list, adjusted: bool = False) -> dict:
    """Aggregate ClaimCheck records into per-summary statistics.

    adjusted=True applies the paper's 2/3 factor to avg_unsupported, reflecting
    that ~1/3 of model-detected hallucinations are false positives (Appendix B).
    """
    if not checks:
        return {"avg_unsupported": 0.0, "pct_any_unsupported": 0.0, "total": 0}
    by_example: dict[str, list] = {}
    for c in checks:
        by_example.setdefault(c.example_id, []).append(c)
    per = [sum(1 for c in v if not c.supported) for v in by_example.values()]
    avg = sum(per) / len(per)
    if adjusted:
        avg *= HALLUCINATION_ADJUSTMENT
    return {
        "avg_unsupported": avg,
        "pct_any_unsupported": sum(1 for x in per if x > 0) / len(per),
        "total": len(by_example),
    }
