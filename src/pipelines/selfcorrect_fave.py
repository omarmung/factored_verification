"""Self-correction baseline (Appendix A.3 of the paper).

The model is asked to give "VERY harsh" feedback on its own summary, then
revise it — no factored claim decomposition or external verification.
Saves results to results/revisions/fave_{model_tag}_selfcorrect.jsonl so
fave-reverify --reviser-model selfcorrect can compare against factored revision.
"""
from __future__ import annotations

import asyncio

from ..datasets.fave import load_fave_examples
from ..io_utils import append_jsonl, existing_ids, load_prompt, read_jsonl
from ..llm import llm
from ..parse_utils import strip_corrected_prefix
from ..schemas import FaveExample, GeneratedSummary, RevisionResult
from ..settings import settings

_REVISER_TAG = "selfcorrect"


def _render_feedback_prompt(ex: FaveExample, summary: str, template: str) -> str:
    papers_text = "\n\n".join(
        f"[{p.paper_id}] {p.title}\n{p.abstract}" for p in ex.papers
    )
    return (
        template
        .replace("{query}", ex.query)
        .replace("{papers}", papers_text)
        .replace("{summary}", summary)
    )


async def run_selfcorrect_fave(
    model: str,
    data_path: str | None = None,
    limit: int | None = None,
) -> None:
    examples = {ex.example_id: ex for ex in load_fave_examples(data_path)}
    model_tag = model.replace("/", "_")

    summaries = read_jsonl(
        settings.results_generations / f"fave_{model_tag}.jsonl",
        GeneratedSummary,
    )
    if limit:
        summaries = summaries[:limit]

    out_path = settings.results_revisions / f"fave_{model_tag}_{_REVISER_TAG}.jsonl"
    done = existing_ids(out_path, "example_id")

    feedback_template = load_prompt("fave_selfcorrect_feedback")
    revision_template = load_prompt("fave_revision_from_self_feedback")
    sem = asyncio.Semaphore(settings.concurrency)

    async def process(summary: GeneratedSummary) -> None:
        if summary.example_id in done:
            return
        ex = examples.get(summary.example_id)
        if ex is None:
            return
        async with sem:
            # Step 1: ask model for harsh self-feedback
            feedback_prompt = _render_feedback_prompt(ex, summary.summary_text, feedback_template)
            self_feedback = await llm.complete_text(feedback_prompt, model=model)

            # Step 2: revise based on self-feedback
            revision_prompt = (
                revision_template
                .replace("{original_summary}", summary.summary_text)
                .replace("{self_feedback}", self_feedback)
            )
            raw = await llm.complete_text(revision_prompt, model=model)
            revised = strip_corrected_prefix(raw)

            append_jsonl(out_path, RevisionResult(
                example_id=summary.example_id,
                original_summary=summary.summary_text,
                critique_bundle=self_feedback,
                revised_summary=revised,
            ))

    await asyncio.gather(*[process(s) for s in summaries])
    if out_path.exists() and out_path.stat().st_size:
        print(f"Saved to {out_path}")
        print(f"To verify: python -m src.cli fave-reverify --reviser-model {_REVISER_TAG}")
    else:
        print("Nothing to process.")
