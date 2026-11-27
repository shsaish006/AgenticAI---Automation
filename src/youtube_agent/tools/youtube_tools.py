"""YouTube metadata, transcript, download, and FFmpeg media processing tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from youtube_agent.tools.base import BaseTool, ToolContext, ToolResult
from youtube_agent.utils.text import extract_video_id


class FetchVideoMetadataTool(BaseTool):
    name = "fetch_video_metadata"
    description = (
        "Fetch YouTube video metadata (title, channel, duration, views, description, tags) "
        "for a YouTube URL using yt-dlp and save metadata.json."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "YouTube video URL."}
            },
            "required": ["url"],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        url = kwargs.get("url") or ctx.state.input_value
        metadata = ctx.youtube.fetch_metadata(url)
        ctx.state.metadata = metadata
        saved_path = ctx.storage.save_metadata(Path(ctx.state.project_dir), metadata)
        return ToolResult(
            success=True,
            summary=f"Fetched metadata for '{metadata.title}' by {metadata.channel}.",
            data={"title": metadata.title, "channel": metadata.channel, "path": str(saved_path)},
        )


class ExtractTranscriptTool(BaseTool):
    name = "extract_transcript"
    description = (
        "Extract video transcript/captions for a YouTube URL (with yt-dlp subtitle fallback) "
        "and save transcript.txt and transcript.json."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "YouTube video URL."}
            },
            "required": ["url"],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        url = kwargs.get("url") or ctx.state.input_value
        transcript = ctx.youtube.extract_transcript(url)
        ctx.state.transcript = transcript
        json_path, txt_path = ctx.storage.save_transcript(Path(ctx.state.project_dir), transcript)
        return ToolResult(
            success=True,
            summary=(
                f"Extracted {len(transcript.segments)} transcript segments "
                f"({transcript.language}, source={transcript.source})."
            ),
            data={
                "segments": len(transcript.segments),
                "language": transcript.language,
                "txt_path": str(txt_path),
                "json_path": str(json_path),
            },
        )


class DownloadMediaTool(BaseTool):
    name = "download_media"
    description = (
        "Download video or audio from a YouTube URL using yt-dlp into the project media folder."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "YouTube video URL."},
                "audio_only": {
                    "type": "boolean",
                    "description": "Download only the best audio track instead of video.",
                },
            },
            "required": ["url"],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        url = kwargs.get("url") or ctx.state.input_value
        audio_only = bool(kwargs.get("audio_only", False))
        media_dir = Path(ctx.state.project_dir) / "media"
        artifact = ctx.youtube.download_media(url, media_dir, audio_only=audio_only)
        ctx.state.media_artifacts.append(artifact)
        return ToolResult(
            success=True,
            summary=f"Downloaded {artifact.kind} ({artifact.format}) to {artifact.file_path}.",
            data=artifact.model_dump(mode="json"),
        )


class ProcessVideoMediaTool(BaseTool):
    name = "process_video_media"
    description = (
        "Run FFmpeg processing on downloaded media or generated thumbnails: extract audio, "
        "trim a clip, normalize audio, or render an MP4 from a thumbnail image + audio track."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["extract_audio", "trim_clip", "normalize_audio", "render_preview"],
                    "description": "FFmpeg processing operation to perform.",
                },
                "input_path": {
                    "type": "string",
                    "description": "Optional explicit input file path; defaults to latest media artifact.",
                },
                "start_seconds": {"type": "number", "description": "Clip start offset in seconds."},
                "duration_seconds": {"type": "number", "description": "Clip duration in seconds."},
            },
            "required": ["operation"],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        operation = str(kwargs.get("operation", "extract_audio"))
        media_dir = Path(ctx.state.project_dir) / "media"
        media_dir.mkdir(parents=True, exist_ok=True)

        explicit_input = kwargs.get("input_path")
        source_path: Path | None = Path(explicit_input) if explicit_input else None
        if source_path is None and ctx.state.media_artifacts:
            source_path = Path(ctx.state.media_artifacts[-1].file_path)

        if operation == "render_preview":
            if not ctx.state.thumbnails:
                return ToolResult(
                    success=False,
                    summary="Cannot render preview video without a generated thumbnail.",
                    error="No thumbnails available in workflow state.",
                )
            audio_art = next(
                (a for a in reversed(ctx.state.media_artifacts) if "audio" in a.kind),
                None,
            )
            if not audio_art:
                return ToolResult(
                    success=False,
                    summary="Cannot render preview video without an audio track.",
                    error="No audio artifact available in workflow state.",
                )
            thumb_path = Path(ctx.state.thumbnails[0].final_image_path)
            out_path = media_dir / "rendered_preview.mp4"
            artifact = ctx.ffmpeg.render_image_audio_video(
                thumb_path, Path(audio_art.file_path), out_path
            )
            ctx.state.media_artifacts.append(artifact)
            return ToolResult(
                success=True,
                summary=f"Rendered MP4 preview at {artifact.file_path}.",
                data=artifact.model_dump(mode="json"),
            )

        if source_path is None or not source_path.exists():
            # If a URL is in state, give an actionable hint
            hint = (
                "Call download_media first."
                if extract_video_id(ctx.state.input_value)
                else "Provide an existing input_path."
            )
            return ToolResult(
                success=False,
                summary=f"Input media file not found. {hint}",
                error=f"Missing input media for operation '{operation}'. {hint}",
            )

        if operation == "extract_audio":
            out_path = media_dir / f"{source_path.stem}.mp3"
            artifact = ctx.ffmpeg.extract_audio(source_path, out_path, audio_format="mp3")
        elif operation == "trim_clip":
            start_s = float(kwargs.get("start_seconds", 0.0))
            dur_s = float(kwargs.get("duration_seconds", 30.0))
            out_path = media_dir / f"{source_path.stem}_clip_{int(start_s)}s.mp4"
            artifact = ctx.ffmpeg.trim_clip(source_path, out_path, start_s, dur_s)
        elif operation == "normalize_audio":
            out_path = media_dir / f"{source_path.stem}_normalized.mp3"
            artifact = ctx.ffmpeg.normalize_audio(source_path, out_path)
        else:
            return ToolResult(
                success=False,
                summary=f"Unsupported FFmpeg operation '{operation}'.",
                error=f"Unsupported operation: {operation}",
            )

        ctx.state.media_artifacts.append(artifact)
        return ToolResult(
            success=True,
            summary=f"Completed FFmpeg {operation}: {artifact.file_path}.",
            data=artifact.model_dump(mode="json"),
        )
