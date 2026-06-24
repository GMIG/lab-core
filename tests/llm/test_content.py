from __future__ import annotations

from lab_core.llm.content import (
    has_openai_responses_content,
    message_content_text,
)


def test_message_content_text_returns_plain_string_unchanged() -> None:
    assert message_content_text("Plain answer.") == "Plain answer."


def test_message_content_text_extracts_final_openai_responses_text() -> None:
    content = [
        {
            "id": "rs_1",
            "type": "reasoning",
            "format": "openai-responses-v1",
            "summary": [
                {
                    "type": "summary_text",
                    "text": "Internal reasoning summary.",
                }
            ],
            "encrypted_content": "secret",
        },
        {
            "id": "msg_1",
            "type": "text",
            "text": "Final answer.",
            "phase": "final_answer",
            "annotations": [],
        },
    ]

    assert has_openai_responses_content(content) is True
    assert message_content_text(content) == "Final answer."


def test_message_content_text_accepts_text_block_without_phase() -> None:
    content = [{"type": "text", "text": "Visible text."}]

    assert has_openai_responses_content(content) is False
    assert message_content_text(content) == "Visible text."


def test_message_content_text_falls_back_for_unknown_content() -> None:
    content = [{"type": "reasoning", "summary": []}]

    assert message_content_text(content) == str(content)
