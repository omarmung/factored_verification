from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Type, TypeVar

from inspect_ai.model import ChatMessageUser, get_model
from pydantic import BaseModel

from .settings import settings

T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Async LLM wrapper using inspect-ai's model API with disk caching.

    Uses inspect-ai's get_model() so any provider inspect-ai supports works
    (OpenAI, Anthropic, etc.) by setting the appropriate API key.
    """

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, model: str, prompt: str, mode: str) -> str:
        return hashlib.sha256(f"{model}:{mode}:{prompt}".encode()).hexdigest()

    def _read(self, key: str) -> str | None:
        p = self.cache_dir / f"{key}.json"
        return json.loads(p.read_text())["r"] if p.exists() else None

    def _write(self, key: str, value: str) -> None:
        (self.cache_dir / f"{key}.json").write_text(json.dumps({"r": value}))

    async def complete_text(self, prompt: str, model: str) -> str:
        key = self._key(model, prompt, "txt")
        if (cached := self._read(key)) is not None:
            return cached
        m = get_model(model)
        out = await m.generate([ChatMessageUser(content=prompt)])
        self._write(key, out.completion)
        return out.completion

    async def complete_json(self, prompt: str, model: str, schema: Type[T]) -> T:
        json_prompt = (
            prompt
            + f"\n\nRespond with ONLY valid JSON. Required fields: "
            + json.dumps(list(schema.model_fields.keys()))
        )
        key = self._key(model, json_prompt, f"json:{schema.__name__}")
        if (cached := self._read(key)) is not None:
            return _parse_model_json(cached, schema)
        m = get_model(model)
        out = await m.generate([ChatMessageUser(content=json_prompt)])
        self._write(key, out.completion)
        return _parse_model_json(out.completion, schema)


def _parse_model_json(text: str, schema: Type[T]) -> T:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    raw = m.group() if m else text
    return schema.model_validate_json(raw)


llm = LLMClient()
