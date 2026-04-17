from __future__ import annotations

import asyncio

from ..io_utils import append_jsonl, existing_ids, load_prompt, read_jsonl
from ..llm import llm
from ..parse_utils import build_factored_critique, strip_corrected_prefix
from ..schemas import ClaimCheck, GeneratedSummary, RevisionResult
from ..settings import settings


async def run_revise_fave(
    model: str,
    reviser_model: str,
    judge_model: str | None = None,
    data_path: str | None = None,
    limit: int | None = None,
) -> None:
    model_tag = model.replace("/", "_")
    reviser_tag = reviser_model.replace("/", "_")
    judge_tag = (judge_model or model).replace("/", "_")

    summaries = read_jsonl(
        settings.results_generations / f"fave_{model_tag}.jsonl",
        GeneratedSummary,
    )
    checks = read_jsonl(
        settings.results_claim_checks / f"fave_{model_tag}_{judge_tag}.jsonl",
        ClaimCheck,
    )
    if limit:
        summaries = summaries[:limit]

    out_path = settings.results_revisions / f"fave_{model_tag}_{reviser_tag}.jsonl"
    done = existing_ids(out_path, "example_id")

    by_example: dict[str, list[ClaimCheck]] = {}
    for c in checks:
        by_example.setdefault(c.example_id, []).append(c)

    template = load_prompt("fave_revision_from_critiques")
    sem = asyncio.Semaphore(settings.concurrency)

    async def process(summary: GeneratedSummary) -> None:
        if summary.example_id in done:
            return
        bad_checks = [c for c in by_example.get(summary.example_id, []) if not c.supported]
        if not bad_checks:
            return
        async with sem:
            critique_bundle = build_factored_critique(bad_checks)
            prompt = (
                template
                .replace("{original_summary}", summary.summary_text)
                .replace("{critique_bundle}", critique_bundle)
            )
            raw = await llm.complete_text(prompt, model=reviser_model)
            revised = strip_corrected_prefix(raw)
            append_jsonl(out_path, RevisionResult(
                example_id=summary.example_id,
                original_summary=summary.summary_text,
                critique_bundle=critique_bundle,
                revised_summary=revised,  # "Corrected summary:" prefix already stripped
            ))

    await asyncio.gather(*[process(s) for s in summaries])
    if out_path.exists() and out_path.stat().st_size:
        print(f"Saved to {out_path}")
    else:
        print("No revisions needed (all claims were supported).")
