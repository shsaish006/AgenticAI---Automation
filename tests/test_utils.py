"""Unit tests for URL parsing, slugification, and JSON extraction utilities."""

from __future__ import annotations

import pytest

from youtube_agent.utils.text import extract_json_object, extract_video_id, is_youtube_url, slugify


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abcDEF_1234", "abcDEF_1234"),
        ("https://www.youtube.com/embed/abcDEF_1234", "abcDEF_1234"),
        ("https://music.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("How AI Agents Work", None),
        ("https://example.com/watch?v=dQw4w9WgXcQ", None),
        ("", None),
    ],
)
def test_extract_video_id(url: str, expected_id: str | None) -> None:
    assert extract_video_id(url) == expected_id
    assert is_youtube_url(url) is (expected_id is not None)


def test_slugify() -> None:
    assert slugify("How AI Agents Work in 2026!") == "how-ai-agents-work-in-2026"
    assert slugify("   ---   ") == "youtube-project"
    assert len(slugify("a " * 60, max_length=25)) <= 25


def test_extract_json_object_variants() -> None:
    fenced = "```json\n{\"hello\": \"world\", \"n\": 2}\n```"
    assert extract_json_object(fenced) == {"hello": "world", "n": 2}

    wrapped = "Here is your output:\n{\"ok\": true}\nHope that helps!"
    assert extract_json_object(wrapped) == {"ok": True}

    with pytest.raises(ValueError):
        extract_json_object("no json here")
