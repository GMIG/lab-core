from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from time import perf_counter
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.runnables import RunnableConfig


logger = logging.getLogger(__name__)
DEFAULT_LOG_LEVEL = "WARNING"
LOG_LEVEL_CHOICES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_SAFE_METADATA_KEYS = (
    "phase",
    "actor_id",
    "corpus_id",
    "session_id",
    "provider",
    "model",
)


def duration_ms(started_at: float) -> int:
    return round((perf_counter() - started_at) * 1000)


def add_log_level_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVEL_CHOICES,
        default=DEFAULT_LOG_LEVEL,
        help="Console logging level; INFO enables concise runtime lifecycle logs.",
    )


def configure_runtime_logging(
    log_level: str,
    *,
    logger_names: Iterable[str] = (),
) -> None:
    level = getattr(logging, log_level.upper())
    logging.basicConfig(level=level, format="%(levelname)s:%(message)s")
    for logger_name in logger_names:
        logging.getLogger(logger_name).setLevel(level)


def _safe_metadata(metadata: dict[str, Any] | None) -> dict[str, str]:
    values = metadata or {}
    return {
        key: str(values[key])
        for key in _SAFE_METADATA_KEYS
        if values.get(key) is not None
    }


def _format_fields(fields: dict[str, Any]) -> str:
    return " ".join(f"{key}={value}" for key, value in fields.items())


def _usage_fields(response: LLMResult) -> dict[str, int]:
    output = response.llm_output or {}
    raw_usage = output.get("token_usage")
    if not isinstance(raw_usage, dict):
        return {}
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance((value := raw_usage.get(key)), int)
    }


def invocation_config(
    *,
    phase: str,
    provider: str,
    model: str,
    actor_id: str | None = None,
    corpus_id: str | None = None,
    session_id: str | None = None,
) -> RunnableConfig:
    metadata = _safe_metadata(
        {
            "phase": phase,
            "actor_id": actor_id,
            "corpus_id": corpus_id,
            "session_id": session_id,
            "provider": provider,
            "model": model,
        }
    )
    return {
        "callbacks": [LocalInvocationCallback()],
        "metadata": metadata,
    }


class LocalInvocationCallback(AsyncCallbackHandler):
    def __init__(self) -> None:
        self._active_runs: dict[UUID, tuple[float, dict[str, str]]] = {}

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, kwargs
        fields = _safe_metadata(metadata)
        self._active_runs[run_id] = (perf_counter(), fields)
        try:
            logger.info("llm.start %s", _format_fields(fields))
        except Exception:
            return

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            **_usage_fields(response),
        }
        try:
            logger.info("llm.end %s", _format_fields(output_fields))
        except Exception:
            return

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        del kwargs
        started_at, fields = self._active_runs.pop(run_id, (perf_counter(), {}))
        output_fields: dict[str, Any] = {
            **fields,
            "duration_ms": duration_ms(started_at),
            "error": type(error).__name__,
        }
        try:
            logger.warning("llm.error %s", _format_fields(output_fields))
        except Exception:
            return
