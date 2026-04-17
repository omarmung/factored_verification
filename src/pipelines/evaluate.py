from __future__ import annotations

from ..io_utils import read_jsonl, write_json
from ..metrics import HALLUCINATION_ADJUSTMENT, summarize_claim_checks
from ..schemas import ClaimCheck
from ..settings import settings


def run_fave_evaluate(model: str, judge_model: str) -> dict:
    model_tag = model.replace("/", "_")
    judge_tag = judge_model.replace("/", "_")

    original_checks = read_jsonl(
        settings.results_claim_checks / f"fave_{model_tag}_{judge_tag}.jsonl",
        ClaimCheck,
    )
    revised_checks = read_jsonl(
        settings.results_claim_checks / f"fave_{model_tag}_{judge_tag}_revised.jsonl",
        ClaimCheck,
    )

    before_raw = summarize_claim_checks(original_checks, adjusted=False)
    after_raw = summarize_claim_checks(revised_checks, adjusted=False)
    before_adj = summarize_claim_checks(original_checks, adjusted=True)
    after_adj = summarize_claim_checks(revised_checks, adjusted=True)

    result = {
        "model": model,
        "judge_model": judge_model,
        "adjustment_factor": HALLUCINATION_ADJUSTMENT,
        "before": before_adj,
        "after": after_adj,
        "before_raw": before_raw,
        "after_raw": after_raw,
    }
    write_json(settings.results_metrics / "fave_before_after.json", result)

    print("\n=== FAVE Before/After (numbers adjusted by 2/3 per paper Appendix B) ===")
    for label, adj, raw in [
        ("Before revision", before_adj, before_raw),
        ("After revision ", after_adj, after_raw),
    ]:
        if raw["total"] == 0:
            print(f"\n{label}: no data")
            continue
        print(f"\n{label}:")
        print(f"  Summaries evaluated:                       {raw['total']}")
        print(f"  Avg hallucinations per summary (adjusted): {adj['avg_unsupported']:.3f}")
        print(f"  Avg hallucinations per summary (raw):      {raw['avg_unsupported']:.3f}")
        print(f"  % summaries with any hallucination:        {raw['pct_any_unsupported'] * 100:.1f}%")

    return result
