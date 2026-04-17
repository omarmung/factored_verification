"""Inspect-ai Task for FAVE sentence-level verification.

Each sample is a generated summary. The solver:
  1. Splits the summary into sentences.
  2. Parses [P1]-style citations from each sentence.
  3. Verifies each cited sentence against its cited abstracts only.
  4. Saves ClaimCheck records to disk.

The scorer reports whether the summary has any unsupported claim (0/1).
Aggregate mean() gives the fraction of summaries with hallucinations.

Use use_revised=True to run the same pipeline on revised summaries for
before/after comparison. Revised checks go to a separate JSONL file.
"""
from __future__ import annotations

from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ModelOutput, get_model
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.scorer import Target
from inspect_ai.solver import Generate, TaskState, solver

from ..citation_utils import sentence_claims_from_summary
from ..io_utils import append_jsonl, load_prompt, read_jsonl
from ..parse_utils import parse_critique_response
from ..schemas import ClaimCheck, FaveExample, GeneratedSummary, Paper, RevisionResult
from ..settings import settings


@task
def fave_verification(
    model_name: str,
    judge_model: str | None = None,
    reviser_model: str | None = None,
    data_path: str | None = None,
    limit: int | None = None,
    use_revised: bool = False,
) -> Task:
    """Verify FAVE summaries (original or revised) sentence by sentence."""
    from ..datasets.fave import load_fave_examples

    model_tag = model_name.replace("/", "_")
    judge_tag = (judge_model or model_name).replace("/", "_")
    reviser_tag = (reviser_model or judge_model or model_name).replace("/", "_")

    if use_revised:
        revisions = read_jsonl(
            settings.results_revisions / f"fave_{model_tag}_{reviser_tag}.jsonl",
            RevisionResult,
        )
        summaries = [
            GeneratedSummary(
                example_id=r.example_id,
                model_name=model_name,
                prompt_version=settings.prompt_version,
                summary_text=r.revised_summary,
            )
            for r in revisions
        ]
    else:
        summaries = read_jsonl(
            settings.results_generations / f"fave_{model_tag}.jsonl",
            GeneratedSummary,
        )

    if limit:
        summaries = summaries[:limit]

    examples = {ex.example_id: ex for ex in load_fave_examples(data_path)}
    out_suffix = "_revised" if use_revised else ""
    out_path = settings.results_claim_checks / f"fave_{model_tag}_{judge_tag}{out_suffix}.jsonl"

    samples = [
        Sample(
            input=s.summary_text,
            target="",
            metadata={
                "example_id": s.example_id,
                "papers": [p.model_dump() for p in examples[s.example_id].papers],
                "out_path": str(out_path),
            },
        )
        for s in summaries
        if s.example_id in examples
    ]

    return Task(
        dataset=MemoryDataset(samples),
        solver=[fave_verify_solver()],
        scorer=fave_unsupported_scorer(),
    )


@solver
def fave_verify_solver():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        example_id = state.metadata["example_id"]
        summary_text = state.input_text
        out_path = Path(state.metadata["out_path"])

        papers = [Paper(**p) for p in state.metadata["papers"]]
        example = FaveExample(example_id=example_id, query="", papers=papers)
        claims = sentence_claims_from_summary(example, summary_text)

        template = load_prompt("fave_claim_critique")
        check_results: list[ClaimCheck] = []

        for claim in claims:
            if not claim.cited_paper_ids:
                continue
            cited = [p for p in papers if p.paper_id in claim.cited_paper_ids]
            papers_text = "\n\n".join(
                f"[{p.paper_id}] {p.title}\n{p.abstract}" for p in cited
            )
            prompt = template.replace("{claim}", claim.sentence_text).replace("{papers}", papers_text)
            out = await model.generate([ChatMessageUser(content=prompt)])
            parsed = parse_critique_response(out.completion)
            check = ClaimCheck(
                example_id=example_id,
                sentence_id=claim.sentence_id,
                sentence_text=claim.sentence_text,
                cited_paper_ids=claim.cited_paper_ids,
                critique=parsed["critique"],
                supported=parsed["supported"],
                revised_claim=parsed.get("revised_claim"),
                confidence=parsed["confidence"],
            )
            check_results.append(check)
            append_jsonl(out_path, check)

        num_cited = len(check_results)
        num_unsupported = sum(1 for c in check_results if not c.supported)
        state.store.set("num_cited", num_cited)
        state.store.set("num_unsupported", num_unsupported)
        state.output = ModelOutput.from_content(
            model=str(state.model),
            content=f"cited:{num_cited} unsupported:{num_unsupported}",
        )
        return state

    return solve


@scorer(metrics=[mean()])
def fave_unsupported_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        num_cited = state.store.get("num_cited", 0)
        num_unsupported = state.store.get("num_unsupported", 0)
        has_unsupported = num_unsupported > 0
        return Score(
            value=1 if has_unsupported else 0,
            answer=str(num_unsupported),
            explanation=f"cited={num_cited} unsupported={num_unsupported}",
            metadata={
                "example_id": state.metadata["example_id"],
                "num_cited": num_cited,
                "num_unsupported": num_unsupported,
            },
        )

    return score


