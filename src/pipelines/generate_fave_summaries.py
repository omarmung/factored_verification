from __future__ import annotations

import asyncio

from ..datasets.fave import load_fave_examples
from ..io_utils import append_jsonl, existing_ids, load_prompt
from ..llm import llm
from ..schemas import FaveExample, GeneratedSummary
from ..settings import settings


def _render_prompt(ex: FaveExample, template: str) -> str:
    papers_text = "\n\n".join(
        f"[{p.paper_id}] {p.title}\n{p.abstract}" for p in ex.papers
    )
    return template.replace("{query}", ex.query).replace("{papers}", papers_text)


async def run_generate_fave(
    model: str,
    data_path: str | None = None,
    limit: int | None = None,
) -> None:
    examples = load_fave_examples(data_path)
    if limit:
        examples = examples[:limit]

    out_path = settings.results_generations / f"fave_{model.replace('/', '_')}.jsonl"
    done = existing_ids(out_path, "example_id")
    template = load_prompt("fave_generate_summary")
    sem = asyncio.Semaphore(settings.concurrency)

    async def process(ex: FaveExample) -> None:
        if ex.example_id in done:
            return
        async with sem:
            prompt = _render_prompt(ex, template)
            summary_text = await llm.complete_text(prompt, model=model)
            append_jsonl(out_path, GeneratedSummary(
                example_id=ex.example_id,
                model_name=model,
                prompt_version=settings.prompt_version,
                summary_text=summary_text,
            ))

    await asyncio.gather(*[process(ex) for ex in examples])
    print(f"Saved to {out_path}")
