from __future__ import annotations

import asyncio

from ..citation_utils import sentence_claims_from_summary
from ..datasets.fave import load_fave_examples
from ..io_utils import append_jsonl, existing_ids, load_prompt, read_jsonl
from ..llm import llm
from ..parse_utils import parse_critique_response
from ..schemas import ClaimCheck, FaveExample, GeneratedSummary, SentenceClaim
from ..settings import settings


def _render_critique_prompt(sentence: str, papers: list, template: str) -> str:
    papers_text = "\n\n".join(
        f"[{p.paper_id}] {p.title}\n{p.abstract}" for p in papers
    )
    return template.replace("{claim}", sentence).replace("{papers}", papers_text)


async def run_verify_fave(
    model: str,
    judge_model: str,
    data_path: str | None = None,
    limit: int | None = None,
) -> None:
    examples = {ex.example_id: ex for ex in load_fave_examples(data_path)}
    model_tag = model.replace("/", "_")
    judge_tag = judge_model.replace("/", "_")

    summaries = read_jsonl(
        settings.results_generations / f"fave_{model_tag}.jsonl",
        GeneratedSummary,
    )
    if limit:
        summaries = summaries[:limit]

    out_path = settings.results_claim_checks / f"fave_{model_tag}_{judge_tag}.jsonl"
    done = existing_ids(out_path, "sentence_id")
    template = load_prompt("fave_claim_critique")
    sem = asyncio.Semaphore(settings.concurrency)

    async def process_claim(claim: SentenceClaim, ex: FaveExample) -> None:
        if claim.sentence_id in done or not claim.cited_paper_ids:
            return
        async with sem:
            cited = [p for p in ex.papers if p.paper_id in claim.cited_paper_ids]
            prompt = _render_critique_prompt(claim.sentence_text, cited, template)
            response = await llm.complete_text(prompt, model=judge_model)
            parsed = parse_critique_response(response)
            append_jsonl(out_path, ClaimCheck(
                example_id=claim.example_id,
                sentence_id=claim.sentence_id,
                sentence_text=claim.sentence_text,
                cited_paper_ids=claim.cited_paper_ids,
                critique=parsed["critique"],
                supported=parsed["supported"],
                revised_claim=parsed.get("revised_claim"),
                confidence=parsed["confidence"],
            ))

    tasks = []
    for summary in summaries:
        if summary.example_id not in examples:
            continue
        ex = examples[summary.example_id]
        for claim in sentence_claims_from_summary(ex, summary.summary_text):
            tasks.append(process_claim(claim, ex))

    await asyncio.gather(*tasks)
    print(f"Saved to {out_path}")
