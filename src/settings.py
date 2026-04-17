from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent


class Settings:
    default_model: str = os.getenv("DEFAULT_MODEL", "openai/gpt-4o")
    judge_model: str = os.getenv("JUDGE_MODEL", os.getenv("DEFAULT_MODEL", "openai/gpt-4o"))
    reviser_model: str = os.getenv("REVISER_MODEL", os.getenv("DEFAULT_MODEL", "openai/gpt-4o"))

    data_raw: Path = BASE_DIR / "data" / "raw"
    results_generations: Path = BASE_DIR / "results" / "generations"
    results_claim_checks: Path = BASE_DIR / "results" / "claim_checks"
    results_revisions: Path = BASE_DIR / "results" / "revisions"
    results_metrics: Path = BASE_DIR / "results" / "metrics"
    prompts_dir: Path = BASE_DIR / "prompts"
    cache_dir: Path = BASE_DIR / ".cache" / "llm"

    concurrency: int = int(os.getenv("CONCURRENCY", "5"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))

    halueval_train_fraction: float = 0.05
    halueval_test_fraction: float = 0.20
    halueval_seed: int = 42
    prompt_version: str = "v1"


settings = Settings()
