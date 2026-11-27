"""Tools for TTS voiceover, faceless MP4 rendering, vertical Shorts, and YouTube publishing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from youtube_agent.agents.specialized import ShortsDirectorAgent
from youtube_agent.tools.base import BaseTool, ToolContext, ToolResult
from youtube_agent.utils.text import extract_video_id


class GenerateVoiceoverTool(BaseTool):
    name = "generate_voiceover"
    description = (
        "Synthesize spoken narration MP3 and timed SRT subtitles from the generated script "
        "using the configured TTS provider (Edge neural TTS or OpenAI TTS)."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "voice": {
                    "type": "string",
                    "description": "Optional voice identifier override.",
                }
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        if not ctx.state.script:
            return ToolResult(
                success=False,
                summary="No script found. Run generate_script before generate_voiceover.",
                error="Missing script in workflow state.",
            )
        media_dir = Path(ctx.state.project_dir) / "media"
        voiceover = ctx.tts.synthesize_script(
            ctx.state.script,
            media_dir=media_dir,
            voice=kwargs.get("voice"),
        )
        ctx.state.voiceover = voiceover
        return ToolResult(
            success=True,
            summary=f"Synthesized voiceover ({voiceover.provider}/{voiceover.voice}) at {voiceover.audio_path}.",
            data=voiceover.model_dump(mode="json"),
        )


class RenderFacelessVideoTool(BaseTool):
    name = "render_faceless_video"
    description = (
        "Assemble a 1080p MP4 faceless video from generated thumbnail/visual frames, "
        "TTS voiceover audio, and optional burned-in SRT captions via FFmpeg."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "burn_subtitles": {
                    "type": "boolean",
                    "description": "Whether to burn SRT captions into the rendered MP4.",
                }
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        if not ctx.state.voiceover:
            if ctx.state.script:
                # Proactively synthesize voiceover if script exists
                media_dir = Path(ctx.state.project_dir) / "media"
                ctx.state.voiceover = ctx.tts.synthesize_script(ctx.state.script, media_dir=media_dir)
            else:
                return ToolResult(
                    success=False,
                    summary="No voiceover audio or script found. Run generate_script and generate_voiceover first.",
                    error="Missing voiceover in workflow state.",
                )

        burn_subs = bool(kwargs.get("burn_subtitles", True))
        image_paths = [Path(t.raw_image_path) for t in ctx.state.thumbnails if Path(t.raw_image_path).exists()]
        if not image_paths:
            image_paths = [Path(t.final_image_path) for t in ctx.state.thumbnails if Path(t.final_image_path).exists()]

        # If image APIs failed due to quota or were skipped, generate high-res scene cards
        if not image_paths and ctx.state.script:
            thumbs_dir = Path(ctx.state.project_dir) / "thumbnails"
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            for idx, sec in enumerate(ctx.state.script.sections, start=1):
                card_path = thumbs_dir / f"scene_{idx}.png"
                ctx.image.compositor.create_slide_card(
                    output_path=card_path,
                    heading=sec.heading,
                    subtext=sec.visual_cue or sec.on_screen_text,
                    badge=ctx.state.script.topic[:40],
                )
                image_paths.append(card_path)

        if not image_paths:
            fallback_card = Path(ctx.state.project_dir) / "thumbnails" / "scene_default.png"
            ctx.image.compositor.create_slide_card(
                output_path=fallback_card,
                heading=ctx.state.script.working_title if ctx.state.script else ctx.state.project_slug,
                subtext="AI-Generated Video Automation",
            )
            image_paths.append(fallback_card)

        audio_path = Path(ctx.state.voiceover.audio_path)
        srt_path = (
            Path(ctx.state.voiceover.subtitle_path)
            if burn_subs and ctx.state.voiceover.subtitle_path
            else None
        )
        out_path = Path(ctx.state.project_dir) / "media" / "final_video.mp4"

        artifact = ctx.ffmpeg.render_faceless_video(
            image_paths=image_paths,
            audio_path=audio_path,
            output_path=out_path,
            subtitle_path=srt_path,
        )
        ctx.state.media_artifacts.append(artifact)
        return ToolResult(
            success=True,
            summary=f"Rendered 1080p MP4 faceless video at {artifact.file_path}.",
            data=artifact.model_dump(mode="json"),
        )


class CreateShortsTool(BaseTool):
    name = "create_youtube_shorts"
    description = (
        "Select high-retention moments from a YouTube video's transcript using AI, download the "
        "source video if needed, and render 9:16 (1080x1920) vertical captioned Shorts via FFmpeg."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "max_clips": {
                    "type": "integer",
                    "description": "Maximum number of vertical Short clips to create (1-3).",
                },
                "burn_subtitles": {
                    "type": "boolean",
                    "description": "Burn transcript captions onto the vertical Short.",
                },
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        if not ctx.state.transcript or not ctx.state.transcript.segments:
            return ToolResult(
                success=False,
                summary="Transcript with timestamps is required to select Shorts.",
                error="Missing transcript segments in workflow state.",
            )

        max_clips = max(1, min(3, int(kwargs.get("max_clips", 2))))
        burn_subs = bool(kwargs.get("burn_subtitles", True))

        director = ShortsDirectorAgent(ctx.llm)
        clips = director.select_clips(
            ctx.state.transcript,
            max_clips=max_clips,
            metadata=ctx.state.metadata,
        )
        ctx.state.short_clips = clips

        # Ensure source video is downloaded
        source_video = next(
            (a for a in ctx.state.media_artifacts if a.kind == "source_video" and Path(a.file_path).exists()),
            None,
        )
        if source_video is None:
            if not extract_video_id(ctx.state.input_value):
                return ToolResult(
                    success=False,
                    summary="Source YouTube URL is required to download media for Shorts.",
                    error="No downloaded source_video and input is not a YouTube URL.",
                )
            source_video = ctx.youtube.download_media(
                ctx.state.input_value,
                Path(ctx.state.project_dir) / "media",
                audio_only=False,
            )
            ctx.state.media_artifacts.append(source_video)

        shorts_dir = Path(ctx.state.project_dir) / "media" / "shorts"
        created_paths: list[str] = []
        for clip in clips:
            srt_path = None
            if burn_subs:
                srt_path = ctx.ffmpeg.write_srt_from_segments(
                    ctx.state.transcript.segments,
                    clip.start_seconds,
                    clip.end_seconds,
                    shorts_dir / f"short_{clip.clip_index}.srt",
                )
            out_path = shorts_dir / f"short_{clip.clip_index}.mp4"
            artifact = ctx.ffmpeg.render_vertical_short(
                input_path=Path(source_video.file_path),
                output_path=out_path,
                start_seconds=clip.start_seconds,
                duration_seconds=max(5.0, clip.end_seconds - clip.start_seconds),
                subtitle_path=srt_path,
            )
            ctx.state.media_artifacts.append(artifact)
            created_paths.append(artifact.file_path)

        return ToolResult(
            success=True,
            summary=f"Created {len(created_paths)} vertical Short(s): {', '.join(created_paths)}",
            data={"paths": created_paths, "clips": [c.model_dump(mode="json") for c in clips]},
        )
