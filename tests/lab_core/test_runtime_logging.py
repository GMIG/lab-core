from __future__ import annotations

import asyncio
import logging
from typing import Any, cast
from uuid import UUID

from langchain_core.outputs import LLMResult

from lab_core.runtime_logging import (
    LocalInvocationCallback,
    configure_runtime_logging,
    duration_ms,
    invocation_config,
)


def test_invocation_config_contains_safe_metadata() -> None:
    config = invocation_config(
        phase="test-phase",
        provider="openrouter",
        model="model-a",
        actor_id="actor-a",
        corpus_id="corpus-a",
        session_id="session-a",
    )

    metadata = cast(dict[str, Any], config.get("metadata"))
    callbacks = cast(list[Any], config.get("callbacks"))

    assert metadata == {
        "phase": "test-phase",
        "provider": "openrouter",
        "model": "model-a",
        "actor_id": "actor-a",
        "corpus_id": "corpus-a",
        "session_id": "session-a",
    }
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], LocalInvocationCallback)


def test_configure_runtime_logging_sets_named_logger_level() -> None:
    configure_runtime_logging("INFO", logger_names=("lab_core_test_logger",))

    assert logging.getLogger("lab_core_test_logger").level == logging.INFO


def test_local_invocation_callback_logs_end(caplog) -> None:
    async def run_callback() -> None:
        callback = LocalInvocationCallback()
        run_id = UUID("00000000-0000-0000-0000-000000000001")

        await callback.on_chat_model_start(
            serialized={"name": "test"},
            messages=[],
            run_id=run_id,
            metadata={"phase": "phase-a", "model": "model-a"},
        )
        await callback.on_llm_end(LLMResult(generations=[]), run_id=run_id)

    with caplog.at_level(logging.INFO, logger="lab_core.runtime_logging"):
        asyncio.run(run_callback())

    assert "llm.start phase=phase-a model=model-a" in caplog.text
    assert "llm.end phase=phase-a model=model-a" in caplog.text


def test_duration_ms_returns_integer() -> None:
    assert isinstance(duration_ms(0), int)
