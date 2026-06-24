from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel


LLMProvider = Literal["openrouter", "ollama"]


class LLMSettings(BaseModel):
    provider: LLMProvider | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: float | None = None
    prompt_path: Path | None = None
    reasoning: dict[str, Any] | None = None
