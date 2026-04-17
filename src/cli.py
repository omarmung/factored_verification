"""CLI entry point. Run from the factored_verification/ directory.

  python -m src.cli --help
  python -m src.cli fave-generate --model openai/gpt-4o --limit 1
"""
from __future__ import annotations

import asyncio
from typing import Optional

import typer

app = typer.Typer(
    help="Factored Verification replication — paper arXiv:2310.10627",
    no_args_is_help=True,
)


# ---------------------------------------------------------------------------
# FAVE pipeline
# ---------------------------------------------------------------------------

@app.command()
def fave_generate(
    model: Optional[str] = typer.Option(None, help="Generation model (e.g. openai/gpt-4o)"),
    data_path: Optional[str] = typer.Option(None, help="Path to fave.json"),
    limit: Optional[int] = typer.Option(None, help="Max examples (useful for debugging)"),
) -> None:
    """Generate cited FAVE summaries from question + 8 abstracts."""
    from .settings import settings
    from .pipelines.generate_fave_summaries import run_generate_fave

    asyncio.run(run_generate_fave(
        model=model or settings.default_model,
        data_path=data_path,
        limit=limit,
    ))


@app.command()
def fave_verify(
    model: Optional[str] = typer.Option(None, help="Generation model (names the input file)"),
    judge_model: Optional[str] = typer.Option(None, help="Verification model"),
    data_path: Optional[str] = typer.Option(None),
    limit: Optional[int] = typer.Option(None),
    no_inspect: bool = typer.Option(False, "--no-inspect", help="Use plain async instead of inspect-ai"),
) -> None:
    """Verify cited sentences in FAVE summaries (runs as inspect-ai eval by default)."""
    from .settings import settings

    m = model or settings.default_model
    jm = judge_model or settings.judge_model

    if no_inspect:
        from .pipelines.verify_fave import run_verify_fave
        asyncio.run(run_verify_fave(model=m, judge_model=jm, data_path=data_path, limit=limit))
    else:
        from inspect_ai import eval as inspect_eval
        from .evals.fave_eval import fave_verification

        results = inspect_eval(
            fave_verification(model_name=m, judge_model=jm, data_path=data_path, limit=limit),
            model=jm,
        )
        _print_fave_results(results[0] if results else None)


@app.command()
def fave_revise(
    model: Optional[str] = typer.Option(None),
    judge_model: Optional[str] = typer.Option(None, help="Model used for verification (to find the right claim-checks file)"),
    reviser_model: Optional[str] = typer.Option(None),
    data_path: Optional[str] = typer.Option(None),
    limit: Optional[int] = typer.Option(None),
) -> None:
    """Revise FAVE summaries using bundled factored critiques."""
    from .settings import settings
    from .pipelines.revise_fave import run_revise_fave

    asyncio.run(run_revise_fave(
        model=model or settings.default_model,
        reviser_model=reviser_model or settings.reviser_model,
        judge_model=judge_model or settings.judge_model,
        data_path=data_path,
        limit=limit,
    ))


@app.command()
def fave_reverify(
    model: Optional[str] = typer.Option(None),
    judge_model: Optional[str] = typer.Option(None),
    reviser_model: Optional[str] = typer.Option(None),
    data_path: Optional[str] = typer.Option(None),
    limit: Optional[int] = typer.Option(None),
) -> None:
    """Re-verify revised summaries (for before/after comparison)."""
    from .settings import settings
    from inspect_ai import eval as inspect_eval
    from .evals.fave_eval import fave_verification
    from .schemas import RevisionResult
    from .io_utils import read_jsonl

    m = model or settings.default_model
    jm = judge_model or settings.judge_model
    rm = reviser_model or settings.reviser_model

    model_tag = m.replace("/", "_")
    reviser_tag = rm.replace("/", "_")
    revisions_path = settings.results_revisions / f"fave_{model_tag}_{reviser_tag}.jsonl"
    revisions = read_jsonl(revisions_path, RevisionResult)

    if not revisions:
        typer.echo("No revised summaries found. Run fave-revise first (or all claims were already supported).")
        return

    results = inspect_eval(
        fave_verification(model_name=m, judge_model=jm, reviser_model=rm, data_path=data_path, limit=limit, use_revised=True),
        model=jm,
    )
    _print_fave_results(results[0] if results else None, label="Re-verification (revised summaries)")


@app.command()
def fave_evaluate(
    model: Optional[str] = typer.Option(None),
    judge_model: Optional[str] = typer.Option(None),
) -> None:
    """Print before/after metrics from saved claim-check files."""
    from .settings import settings
    from .pipelines.evaluate import run_fave_evaluate

    run_fave_evaluate(
        model=model or settings.default_model,
        judge_model=judge_model or settings.judge_model,
    )


@app.command()
def fave_selfcorrect(
    model: Optional[str] = typer.Option(None, help="Model (used for both feedback and revision)"),
    data_path: Optional[str] = typer.Option(None),
    limit: Optional[int] = typer.Option(None),
) -> None:
    """Self-correction baseline: ask model for harsh feedback on its own summary, then revise.

    Saves to results/revisions/fave_{model}_selfcorrect.jsonl.
    Reverify with: fave-reverify --reviser-model selfcorrect
    """
    from .settings import settings
    from .pipelines.selfcorrect_fave import run_selfcorrect_fave

    asyncio.run(run_selfcorrect_fave(
        model=model or settings.default_model,
        data_path=data_path,
        limit=limit,
    ))


# ---------------------------------------------------------------------------
# HaluEval pipeline
# ---------------------------------------------------------------------------

@app.command()
def halueval_detect(
    judge_model: Optional[str] = typer.Option(None, help="Model for decomposition + verification"),
    data_path: Optional[str] = typer.Option(None, help="Path to halueval_summarization.json"),
    limit: Optional[int] = typer.Option(None),
) -> None:
    """Run HaluEval hallucination detection: decompose → verify → threshold → accuracy."""
    from .settings import settings
    from inspect_ai import eval as inspect_eval
    from .evals.halueval_eval import halueval_detection
    from .metrics import choose_threshold, classify_summary
    from .io_utils import write_json

    jm = judge_model or settings.judge_model
    results = inspect_eval(
        halueval_detection(data_path=data_path, limit=limit),
        model=jm,
    )
    if not results:
        return

    samples = results[0].samples or []
    scorer_key = next(
        (k for k in (samples[0].scores or {}) if "halueval" in k),
        None,
    ) if samples else None

    if not scorer_key:
        typer.echo("No halueval scores found in results.")
        return

    train_rows, test_rows = [], []
    for s in samples:
        score = s.scores.get(scorer_key)
        if not score:
            continue
        row = {
            "p_summary": score.metadata["p_summary"],
            "label": score.metadata["true_label"],
        }
        if score.metadata.get("split") == "train":
            train_rows.append(row)
        else:
            test_rows.append(row)

    threshold = choose_threshold(train_rows) if train_rows else 0.5
    correct = sum(
        1 for r in test_rows
        if classify_summary(r["p_summary"], threshold) == (r["label"] == "hallucinated")
    )
    accuracy = correct / len(test_rows) if test_rows else 0.0

    metrics = {
        "threshold": threshold,
        "test_accuracy": accuracy,
        "test_n": len(test_rows),
        "train_n": len(train_rows),
    }
    write_json(settings.results_metrics / "halueval_metrics.json", metrics)

    typer.echo(f"\n=== HaluEval Results ===")
    typer.echo(f"Threshold (chosen on {len(train_rows)} train items): {threshold:.4f}")
    typer.echo(f"Test accuracy ({len(test_rows)} items): {accuracy * 100:.1f}%  ({correct}/{len(test_rows)})")
    typer.echo(f"Results saved to results/metrics/halueval_metrics.json")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_fave_results(log, label: str = "FAVE Verification") -> None:
    if not log or not log.samples:
        return
    samples = log.samples
    total = len(samples)
    scorer_key = next(
        (k for k in (samples[0].scores or {}) if "fave" in k),
        None,
    ) if samples else None
    if not scorer_key:
        return
    with_unsupported = sum(
        1 for s in samples
        if s.scores.get(scorer_key) and s.scores[scorer_key].value == 1
    )
    typer.echo(f"\n=== {label} ===")
    typer.echo(f"Summaries evaluated:               {total}")
    typer.echo(f"With ≥1 unsupported claim:         {with_unsupported} ({with_unsupported / total * 100:.1f}%)")


if __name__ == "__main__":
    app()
