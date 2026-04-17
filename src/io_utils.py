from __future__ import annotations

import json
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel

from .settings import settings

T = TypeVar("T", bound=BaseModel)

try:
    import orjson as _orjson

    def _dumps(obj: dict) -> str:
        return _orjson.dumps(obj).decode()

    def _loads(s: str | bytes) -> dict:
        return _orjson.loads(s)

except ImportError:
    def _dumps(obj: dict) -> str:
        return json.dumps(obj)

    def _loads(s: str | bytes) -> dict:
        return json.loads(s)


def write_jsonl(path: Path, records: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(_dumps(r.model_dump()) + "\n")


def append_jsonl(path: Path, record: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(_dumps(record.model_dump()) + "\n")


def read_jsonl(path: Path, schema: Type[T]) -> list[T]:
    if not path.exists():
        return []
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(schema.model_validate(_loads(line)))
    return items


def existing_ids(path: Path, key: str = "example_id") -> set[str]:
    """Return all values for a given key already present in a JSONL file (for resuming)."""
    if not path.exists():
        return set()
    ids: set[str] = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                obj = _loads(line)
                if key in obj:
                    ids.add(str(obj[key]))
    return ids


def load_prompt(name: str) -> str:
    return (settings.prompts_dir / f"{name}.txt").read_text(encoding="utf-8")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
