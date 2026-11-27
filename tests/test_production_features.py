"""Tests for TTS voiceover, faceless MP4 rendering, vertical Shorts, and YouTube publishing."""

from __future__ import annotations

import base64
import io
import subprocess
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from youtube_agent.models.schemas import (
    MediaArtifact,
    ScriptSection,
    SEOPackage,
    ShortClipBatch,
    ShortClipSpec,
    ThumbnailConcept,
    ThumbnailPromptBatch,
    TranscriptData,
    TranscriptSegment,
    VideoMetadata,
    VideoScript,
    VoiceoverArtifact,
    WorkflowStatus,
)
from youtube_agent.services.ffmpeg_service import FFmpegService
from youtube_agent.services.image_service import ImageGenerationService
from youtube_agent.services.tts_service import TTSService
from youtube_agent.utils.config import Settings
from youtube_agent.workflows.engine import WorkflowEngine


def test_tts_build_narration_and_openai_mock(tmp_path: Path) -> None:
    script = VideoScript(
        topic="Python Agents",
        working_title="Python Agents Explained",
        target_audience="Developers",
        tone="Crisp",
        hook="Stop writing fragile scripts.",
        intro="Here is how real agents work.",
        sections=[ScriptSection(heading="Tools", narration="Give the model typed tools.")],
        outro_cta="Subscribe for part two.",
    )
    narration = TTSService.build_narration_text(script)
    assert "Stop writing fragile scripts." in narration
    assert "Give the model typed tools." in narration

    client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=b"FAKE-MP3-BYTES"))
    )
    settings = Settings(
        tts_provider="openai",
        openai_api_key="sk-test",
        _env_file=None,
    )
    tts = TTSService(settings, client=client)
    artifact = tts.synthesize_script(script, tmp_path / "media")
    assert Path(artifact.audio_path).read_bytes() == b"FAKE-MP3-BYTES"
    assert artifact.provider == "openai"


def test_ffmpeg_write_srt_and_render_commands(tmp_path: Path, monkeypatch) -> None:
    segments = [
        TranscriptSegment(start=10.0, duration=3.0, text="First viral point"),
        TranscriptSegment(start=14.0, duration=4.0, text="Second key insight"),
        TranscriptSegment(start=50.0, duration=2.0, text="Outside window"),
    ]
    srt_path = FFmpegService.write_srt_from_segments(
        segments,
        start_seconds=10.0,
        end_seconds=20.0,
        output_path=tmp_path / "short.srt",
    )
    assert srt_path is not None
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:03,000" in srt_text
    assert "First viral point" in srt_text
    assert "Outside window" not in srt_text

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output=True, text=True, check=False):
        recorded_cmds.append(cmd)
        # Touch output file path (last arg)
        Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[-1]).write_bytes(b"MP4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    settings = Settings(ffmpeg_path="ffmpeg", ffprobe_path=None, _env_file=None)
    monkeypatch.setattr(Settings, "resolve_ffmpeg", lambda self: "ffmpeg")
    monkeypatch.setattr(Settings, "resolve_ffprobe", lambda self: None)

    ffmpeg = FFmpegService(settings)
    img1 = tmp_path / "scene1.png"
    img1.write_bytes(b"PNG")
    aud = tmp_path / "voiceover.mp3"
    aud.write_bytes(b"MP3")

    art = ffmpeg.render_faceless_video(
        image_paths=[img1],
        audio_path=aud,
        output_path=tmp_path / "final_video.mp4",
        subtitle_path=srt_path,
    )
    assert art.kind == "rendered_video"
    assert Path(art.file_path).exists()
    assert any("subtitles=" in arg for arg in recorded_cmds[-1])

    short_art = ffmpeg.render_vertical_short(
        input_path=tmp_path / "final_video.mp4",
        output_path=tmp_path / "short_1.mp4",
        start_seconds=10.0,
        duration_seconds=8.0,
        subtitle_path=srt_path,
    )
    assert short_art.kind == "short_clip"
    assert any("1080:1920" in arg for arg in recorded_cmds[-1])


class _StubLLM:
    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[Any],
        temperature: float = 0.3,
    ) -> Any:
        if schema_model is VideoScript:
            return VideoScript(
                topic="Agentic CLI",
                working_title="Agentic CLI in 5 Minutes",
                target_audience="Developers",
                tone="Crisp",
                hook="Build autonomous CLIs.",
                intro="Let's dive in.",
                sections=[ScriptSection(heading="Core", narration="Connect tools.")],
                outro_cta="Follow for more.",
            )
        if schema_model is SEOPackage:
            return SEOPackage(
                title_options=["Agentic CLI in 5 Minutes"],
                description="Tutorial",
                tags=["python", "ai"],
                hashtags=["#python"],
            )
        if schema_model is ThumbnailPromptBatch:
            return ThumbnailPromptBatch(
                concepts=[
                    ThumbnailConcept(
                        variation_index=1,
                        concept_name="Terminal Glow",
                        visual_hierarchy="Center terminal",
                        color_palette="Cyan & black",
                        subject_and_emotion="Clean hardware",
                        background_scene="Studio",
                        overlay_text="5 MIN CLI",
                        image_prompt="Glowing terminal on dark desk",
                    )
                ]
            )
        if schema_model is ShortClipBatch:
            return ShortClipBatch(
                clips=[
                    ShortClipSpec(
                        clip_index=1,
                        hook_title="Why Scripts Fail",
                        start_seconds=5.0,
                        end_seconds=25.0,
                        reason="Strong opening contrast",
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema: {schema_model}")


class _StubTTS:
    def synthesize_script(self, script: VideoScript, media_dir: Path, voice: str | None = None) -> VoiceoverArtifact:
        media_dir.mkdir(parents=True, exist_ok=True)
        aud = media_dir / "voiceover.mp3"
        srt = media_dir / "captions.srt"
        aud.write_bytes(b"MP3")
        srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nBuild autonomous CLIs.\n", encoding="utf-8")
        return VoiceoverArtifact(
            script_title=script.working_title,
            provider="edge",
            voice="en-US-AndrewMultilingualNeural",
            audio_path=str(aud),
            subtitle_path=str(srt),
        )


class _StubYouTube:
    def fetch_metadata(self, url: str) -> VideoMetadata:
        return VideoMetadata(video_id="dQw4w9WgXcQ", url=url, title="Agent Demo")

    def extract_transcript(self, url: str) -> TranscriptData:
        return TranscriptData(
            video_id="dQw4w9WgXcQ",
            segments=[TranscriptSegment(start=5.0, duration=15.0, text="Why scripts fail")],
            full_text="Why scripts fail",
        )

    def download_media(self, url: str, media_dir: Path, audio_only: bool = False) -> MediaArtifact:
        media_dir.mkdir(parents=True, exist_ok=True)
        vid = media_dir / "dQw4w9WgXcQ.mp4"
        vid.write_bytes(b"VIDEO")
        return MediaArtifact(kind="source_video", file_path=str(vid), format="mp4")


def test_render_faceless_video_and_shorts_pipelines(tmp_path: Path, monkeypatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (640, 360), color=(20, 40, 80)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": png_b64}}]}}
                    ]
                },
            )
        )
    )

    def fake_run(cmd: list[str], capture_output=True, text=True, check=False):
        Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[-1]).write_bytes(b"MP4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    settings = Settings(
        output_dir=tmp_path / "outputs",
        database_path=tmp_path / "outputs" / "youtube_agent.db",
        gemini_api_key="fake",
        _env_file=None,
    )
    monkeypatch.setattr(Settings, "resolve_ffmpeg", lambda self: "ffmpeg")
    monkeypatch.setattr(Settings, "resolve_ffprobe", lambda self: None)

    engine = WorkflowEngine(
        settings=settings,
        youtube=_StubYouTube(),  # type: ignore[arg-type]
        llm=_StubLLM(),  # type: ignore[arg-type]
        image=ImageGenerationService(settings, client=client),
        ffmpeg=FFmpegService(settings),
        tts=_StubTTS(),  # type: ignore[arg-type]
    )

    vid_state = engine.render_faceless_video("Agentic CLI", variations=1)
    assert vid_state.status == WorkflowStatus.COMPLETED
    assert vid_state.voiceover is not None
    assert any(a.kind == "rendered_video" for a in vid_state.media_artifacts)

    shorts_state = engine.create_shorts("https://www.youtube.com/watch?v=dQw4w9WgXcQ", max_clips=1)
    assert shorts_state.status == WorkflowStatus.COMPLETED
    assert len(shorts_state.short_clips) == 1
    assert any(a.kind == "short_clip" for a in shorts_state.media_artifacts)
