"""Inspect-ai Task for HaluEval hallucination detection.

Each sample runs the full factored-verification pipeline:
  1. Decompose the summary into atomic claims.
  2. Verify each claim against the source document.
  3. Compute a summary-level score as the product of claim confidences.

After the eval runs, the CLI extracts train-split scores to choose a threshold,
then reports classification accuracy on the test split.
"""
from __future__ import annotations

import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ModelOutput, get_model
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.scorer import Target
from inspect_ai.solver import Generate, TaskState, solver

from ..io_utils import append_jsonl, load_prompt
from ..metrics import product_score
from ..parse_utils import parse_verify_response
from ..schemas import HaluClaimCheck
from ..settings import settings


@task
def halueval_detection(
    data_path: str | None = None,
    limit: int | None = None,
) -> Task:
    """Run claim decomposition + verification on HaluEval train + test splits."""
    from ..datasets.halueval import load_halueval, make_halueval_splits

    items = load_halueval(data_path)
    train_items, test_items = make_halueval_splits(items)

    tagged = [(item, "train") for item in train_items] + [
        (item, "test") for item in test_items
    ]
    if limit:
        tagged = tagged[:limit]

    samples = [
        Sample(
            input=item.summary_text,
            target=item.label,
            metadata={
                "item_id": item.item_id,
                "document": item.document,
                "label": item.label,
                "split": split,
            },
        )
        for item, split in tagged
    ]

    return Task(
        dataset=MemoryDataset(samples),
        solver=[halueval_pipeline_solver()],
        scorer=halueval_scorer(),
    )


@solver
def halueval_pipeline_solver():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        item_id = state.metadata["item_id"]
        summary = state.input_text
        document = state.metadata["document"]

        # Step 1: decompose summary into atomic claims
        decomp_prompt = load_prompt("halueval_claim_decompose").replace("{summary}", summary)
        decomp_out = await model.generate([ChatMessageUser(content=decomp_prompt)])
        claims = _parse_claims(decomp_out.completion)

        # Step 2: verify each claim against the document
        verify_template = load_prompt("halueval_verify")
        out_path = settings.results_claim_checks / "halueval_claims.jsonl"
        claim_checks: list[HaluClaimCheck] = []

        for i, claim_text in enumerate(claims):
            verify_prompt = (
                verify_template
                .replace("{document}", document)
                .replace("{claim}", claim_text)
            )
            verify_out = await model.generate([ChatMessageUser(content=verify_prompt)])
            supported, confidence = parse_verify_response(verify_out.completion)
            check = HaluClaimCheck(
                item_id=item_id,
                claim_id=f"{item_id}_c{i:03d}",
                claim_text=claim_text,
                supported=supported,
                confidence=confidence,
            )
            claim_checks.append(check)
            append_jsonl(out_path, check)

        # Step 3: aggregate claim confidences into a summary-level score
        p_summary = product_score([c.confidence for c in claim_checks])

        state.store.set("p_summary", p_summary)
        state.store.set("num_claims", len(claims))
        state.output = ModelOutput.from_content(
            model=str(state.model),
            content=f"p_summary:{p_summary:.6f}",
        )
        return state

    return solve


@scorer(metrics=[mean()])
def halueval_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        p_summary = state.store.get("p_summary", 0.5)
        true_label = state.metadata["label"]
        return Score(
            value=p_summary,
            answer=true_label,
            explanation=f"p={p_summary:.4f} label={true_label} nclaims={state.store.get('num_claims', 0)}",
            metadata={
                "item_id": state.metadata["item_id"],
                "split": state.metadata.get("split", "unknown"),
                "p_summary": p_summary,
                "true_label": true_label,
            },
        )

    return score


def _parse_claims(text: str) -> list[str]:
    lines = text.split("\n")
    claims = [
        re.sub(r"^[\-\*•\d]+[.)]\s*", "", ln).strip()
        for ln in lines
        if re.match(r"^\s*[\-\*•\d]", ln)
    ]
    claims = [c for c in claims if len(c) > 5]
    if not claims:
        claims = [ln.strip() for ln in lines if len(ln.strip()) > 10]
    return claims


