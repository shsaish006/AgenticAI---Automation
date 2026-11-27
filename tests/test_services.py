"""Tests for LLM, Image, YouTube, and FFmpeg services using mocks."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel

from youtube_agent.models.schemas import ThumbnailConcept
from youtube_agent.services.ffmpeg_service import FFmpegNotAvailableError, FFmpegService
from youtube_agent.services.image_service import (
    ImageConfigurationError,
    ImageGenerationService,
)
from youtube_agent.services.llm_service import LLMConfigurationError, LLMService
from youtube_agent.services.youtube_service import YouTubeService
from youtube_agent.utils.config import Settings


class _SampleSchema(BaseModel):
    title: str
    score: int


def _make_png_bytes(width: int = 640, height: int = 360) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(25, 110, 210)).save(buf, format="PNG")
    return buf.getvalue()


def test_llm_missing_credentials_raises() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key=None, _env_file=None)
    svc = LLMService(settings)
    with pytest.raises(LLMConfigurationError):
        svc.generate_text("sys", "usr")


def test_llm_gemini_structured_and_tool_planning() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            # First return malformed JSON to verify retry logic
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "not json"}]}}]},
            )
        if calls["count"] == 2:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": '{"title": "Agents", "score": 95}'}]}}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Need script next."},
                                {
                                    "functionCall": {
                                        "name": "generate_script",
                                        "args": {"topic": "Agents"},
                                    }
                                },
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(llm_provider="gemini", gemini_api_key="test-key", _env_file=None)
    svc = LLMService(settings, client=client)

    parsed = svc.generate_structured("sys", "usr", _SampleSchema)
    assert parsed.title == "Agents"
    assert parsed.score == 95

    decision = svc.plan_next_action(
        "sys",
        "ctx",
        [{"name": "generate_script", "description": "desc", "parameters": {"type": "object"}}],
    )
    assert decision.action == "tool_call"
    assert decision.tool_name == "generate_script"
    assert decision.arguments == {"topic": "Agents"}


def test_llm_gemini_model_fallback_on_429() -> None:
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_models.append(request.url.path)
        if "gemini-3.8-flash" in request.url.path:
            return httpx.Response(429, json={"error": {"code": 429, "message": "Quota exceeded"}})
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        gemini_model="gemini-3.8-flash",
        _env_file=None,
    )
    svc = LLMService(settings, client=client)
    out = svc.generate_text("sys", "usr")
    assert out == "fallback ok"
    assert any("gemini-3.8-flash" in p for p in seen_models)
    assert any("gemini-3.7-flash" in p for p in seen_models)


def test_llm_openai_tool_planning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "craft_thumbnail_prompts",
                                        "arguments": json.dumps({"variations": 2}),
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(llm_provider="openai", openai_api_key="sk-test", _env_file=None)
    svc = LLMService(settings, client=client)
    decision = svc.plan_next_action(
        "sys",
        "ctx",
        [{"name": "craft_thumbnail_prompts", "description": "d", "parameters": {"type": "object"}}],
    )
    assert decision.action == "tool_call"
    assert decision.tool_name == "craft_thumbnail_prompts"
    assert decision.arguments == {"variations": 2}


def test_image_service_missing_key_raises(tmp_path: Path) -> None:
    settings = Settings(image_provider="gemini", gemini_api_key=None, _env_file=None)
    svc = ImageGenerationService(settings)
    concept = ThumbnailConcept(
        variation_index=1,
        concept_name="Bold Reveal",
        visual_hierarchy="Left face, right terminal",
        color_palette="Cyan and amber",
        subject_and_emotion="Surprised engineer",
        background_scene="Dark neon studio",
        overlay_text="GAME CHANGER",
        image_prompt="Dramatic studio portrait of engineer next to glowing terminal",
    )
    with pytest.raises(ImageConfigurationError):
        svc.generate_thumbnail(concept, tmp_path)


def test_image_service_imagen_and_pillow_overlay(tmp_path: Path) -> None:
    png_b64 = base64.b64encode(_make_png_bytes()).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"predictions": [{"bytesBase64Encoded": png_b64}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        image_provider="gemini",
        gemini_api_key="test-key",
        gemini_image_model="imagen-3.0-generate-002",
        _env_file=None,
    )
    svc = ImageGenerationService(settings, client=client)
    concept = ThumbnailConcept(
        variation_index=1,
        concept_name="Neon Terminal",
        visual_hierarchy="Center focus",
        color_palette="Blue and gold",
        subject_and_emotion="Focused developer",
        background_scene="Clean dark desk",
        overlay_text="AI CLI AGENTS",
        image_prompt="Cinematic developer desk with glowing holographic CLI",
    )
    result = svc.generate_thumbnail(concept, tmp_path / "thumbnails", apply_text_overlay=True)
    raw_file = Path(result.raw_image_path)
    final_file = Path(result.final_image_path)
    assert raw_file.exists()
    assert final_file.exists()
    with Image.open(final_file) as im:
        assert im.size == (1280, 720)


def test_youtube_service_subtitle_parsers() -> None:
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.500
<c>Hello</c> YouTube creators

00:00:04.000 --> 00:00:06.000
Let's automate!
"""
    segments = YouTubeService._parse_vtt_subtitles(vtt)
    assert len(segments) == 2
    assert segments[0].text == "Hello YouTube creators"
    assert segments[1].start == 4.0

    json3 = json.dumps(
        {
            "events": [
                {"tStartMs": 1500, "dDurationMs": 2000, "segs": [{"utf8": "First line"}]},
                {"tStartMs": 4000, "dDurationMs": 1000, "segs": [{"utf8": "\n"}]},
            ]
        }
    )
    j_segments = YouTubeService._parse_json3_subtitles(json3)
    assert len(j_segments) == 1
    assert j_segments[0].start == 1.5
    assert j_segments[0].text == "First line"


def test_ffmpeg_service_missing_binary_error(tmp_path: Path) -> None:
    settings = Settings(ffmpeg_path="definitely-nonexistent-ffmpeg-binary", _env_file=None)
    svc = FFmpegService(settings)
    assert svc.is_available() is False
    with pytest.raises(FFmpegNotAvailableError):
        svc.extract_audio(tmp_path / "in.mp4", tmp_path / "out.mp3")
