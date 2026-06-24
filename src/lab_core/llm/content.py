from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def has_openai_responses_content(content: Any) -> bool:
    return (
        isinstance(content, list)
        and any(
            isinstance(part, Mapping)
            and part.get("format") == "openai-responses-v1"
            for part in content
        )
    )


def message_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = [
            text
            for part in content
            if (text := _display_text_part(part)) is not None
        ]
        if text_parts:
            return "\n".join(text_parts)

    return str(content)


def _display_text_part(part: Any) -> str | None:
    if not isinstance(part, Mapping):
        return None
    if part.get("type") != "text":
        return None
    text = part.get("text")
    if not isinstance(text, str):
        return None
    if part.get("phase") not in (None, "final_answer"):
        return None
    return text
