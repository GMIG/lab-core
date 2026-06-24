from __future__ import annotations

import json
from pathlib import Path

from lab_core.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OPENROUTER_BASE_URL,
    ProviderSettings,
    find_project_root,
    load_provider_settings,
    merge_llm_settings,
    resolve_llm_paths,
    resolve_path,
)
from lab_core.models import LLMSettings


def test_find_project_root_uses_agents_file(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    nested = root / "a" / "b"
    nested.mkdir(parents=True)
    (root / "AGENTS.MD").write_text("# Agents\n", encoding="utf-8")

    assert find_project_root(nested) == root.resolve()


def test_resolve_path_leaves_absolute_paths_unchanged(tmp_path: Path) -> None:
    absolute = tmp_path / "prompt.md"

    assert resolve_path(tmp_path, absolute) == absolute
    assert resolve_path(tmp_path, "prompts/a.md") == tmp_path / "prompts" / "a.md"
    assert resolve_path(tmp_path, None) is None


def test_resolve_llm_paths_resolves_prompt_path(tmp_path: Path) -> None:
    settings = resolve_llm_paths(
        tmp_path,
        LLMSettings(model="model-a", prompt_path=Path("prompts/a.md")),
    )

    assert settings.prompt_path == tmp_path / "prompts" / "a.md"


def test_merge_llm_settings_overrides_only_explicit_values() -> None:
    merged = merge_llm_settings(
        LLMSettings(
            provider="openrouter",
            model="model-a",
            temperature=0,
            max_tokens=100,
        ),
        LLMSettings(model="model-b", temperature=None, max_tokens=200),
    )

    assert merged == LLMSettings(
        provider="openrouter",
        model="model-b",
        temperature=0,
        max_tokens=200,
    )


def test_load_provider_settings_reads_json_and_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / "settings.json").write_text(
        json.dumps(
            {
                "provider": {
                    "openrouter_base_url": "https://openrouter.example.invalid/v1",
                    "ollama_base_url": "http://ollama.example.invalid:11434",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    settings = load_provider_settings(tmp_path)

    assert settings == ProviderSettings(
        project_root=tmp_path.resolve(),
        openrouter_api_key="test-key",
        openrouter_base_url="https://openrouter.example.invalid/v1",
        ollama_base_url="http://ollama.example.invalid:11434",
    )


def test_provider_settings_defaults_are_safe(tmp_path: Path) -> None:
    settings = ProviderSettings(project_root=tmp_path)

    assert settings.project_root == tmp_path.resolve()
    assert settings.openrouter_api_key is None
    assert settings.openrouter_base_url == DEFAULT_OPENROUTER_BASE_URL
    assert settings.ollama_base_url == DEFAULT_OLLAMA_BASE_URL
