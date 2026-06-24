from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lab_core.models import LLMSettings

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only used before dependencies are installed.
    load_dotenv = None


DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class ProviderSettings(BaseModel):
    project_root: Path = Field(default_factory=lambda: find_project_root())
    openrouter_api_key: str | None = None
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL

    def model_post_init(self, __context: object) -> None:
        self.project_root = self.project_root.resolve()


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "AGENTS.MD").exists() or (path / "AGENTS.md").exists():
            return path
    return current


def resolve_path(project_root: Path, value: Path | str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def resolve_llm_paths(project_root: Path, settings: LLMSettings) -> LLMSettings:
    return settings.model_copy(
        update={"prompt_path": resolve_path(project_root, settings.prompt_path)}
    )


def settings_section(payload: dict[str, Any], name: str) -> dict[str, Any]:
    section = payload.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"settings.json section {name!r} must be an object")
    return section


def load_settings_payload(root: Path) -> dict[str, Any]:
    settings_path = root / "settings.json"
    if not settings_path.exists():
        return {}
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("settings.json must contain a JSON object")
    return payload


def merge_llm_settings(
    base: LLMSettings,
    *overrides: LLMSettings | None,
) -> LLMSettings:
    data = base.model_dump()
    for override in overrides:
        if override is None:
            continue
        for key, value in override.model_dump(exclude_none=True).items():
            data[key] = value
    return LLMSettings.model_validate(data)


def load_provider_settings(project_root: Path | None = None) -> ProviderSettings:
    root = (project_root or find_project_root()).resolve()
    if load_dotenv is not None:
        load_dotenv(root / ".env", override=False)

    payload = load_settings_payload(root)
    provider = settings_section(payload, "provider")
    return ProviderSettings(
        project_root=root,
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY") or None,
        openrouter_base_url=(
            os.getenv("OPENROUTER_BASE_URL")
            or provider.get("openrouter_base_url")
            or DEFAULT_OPENROUTER_BASE_URL
        ),
        ollama_base_url=(
            os.getenv("OLLAMA_BASE_URL")
            or provider.get("ollama_base_url")
            or DEFAULT_OLLAMA_BASE_URL
        ),
    )
