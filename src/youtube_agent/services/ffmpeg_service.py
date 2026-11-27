"""FFmpeg / FFprobe wrapper service for audio and video processing."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from youtube_agent.models.schemas import MediaArtifact, TranscriptSegment
from youtube_agent.utils.config import Settings
from youtube_agent.utils.logging import get_logger

logger = get_logger("services.ffmpeg")


class FFmpegNotAvailableError(RuntimeError):
    """Raised when ffmpeg/ffprobe is not installed or configured."""


class FFmpegExecutionError(RuntimeError):
    """Raised when an ffmpeg command fails."""


class FFmpegService:
    """Runs FFmpeg and FFprobe subprocesses cleanly with structured outputs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_available(self) -> bool:
        return self.settings.resolve_ffmpeg() is not None

    def _require_ffmpeg(self) -> str:
        ffmpeg_bin = self.settings.resolve_ffmpeg()
        if not ffmpeg_bin:
            raise FFmpegNotAvailableError(
                "ffmpeg was not found on your system PATH (nor via FFMPEG_PATH). "
                "Install FFmpeg (e.g., `winget install Gyan.FFmpeg` on Windows or `brew install ffmpeg` on macOS) "
                "or set FFMPEG_PATH in .env."
            )
        return ffmpeg_bin

    def _require_ffprobe(self) -> str:
        ffprobe_bin = self.settings.resolve_ffprobe()
        if not ffprobe_bin:
            raise FFmpegNotAvailableError(
                "ffprobe was not found on your system PATH (nor via FFPROBE_PATH)."
            )
        return ffprobe_bin

    def _run(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        logger.debug("Executing media command: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise FFmpegExecutionError(
                f"Command failed (exit {proc.returncode}): {proc.stderr.strip()[:600]}"
            )
        return proc

    def probe(self, input_path: Path) -> dict[str, Any]:
        """Inspect streams and format metadata using ffprobe."""
        ffprobe_bin = self._require_ffprobe()
        proc = self._run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(input_path),
            ]
        )
        return json.loads(proc.stdout or "{}")

    def extract_audio(
        self,
        input_path: Path,
        output_path: Path,
        audio_format: str = "mp3",
    ) -> MediaArtifact:
        """Extract audio track from a video file."""
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        codec = "libmp3lame" if audio_format == "mp3" else "pcm_s16le"
        self._run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(input_path),
                "-vn",
                "-acodec",
                codec,
                "-q:a",
                "2",
                str(output_path),
            ]
        )
        return self._build_artifact("extracted_audio", output_path, audio_format)

    def trim_clip(
        self,
        input_path: Path,
        output_path: Path,
        start_seconds: float,
        duration_seconds: float,
    ) -> MediaArtifact:
        """Cut a segment from a video or audio file."""
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{start_seconds:.2f}",
                "-i",
                str(input_path),
                "-t",
                f"{duration_seconds:.2f}",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(output_path),
            ]
        )
        return self._build_artifact(
            "trimmed_clip",
            output_path,
            output_path.suffix.lstrip(".") or "mp4",
            details={"start_seconds": start_seconds, "duration_seconds": duration_seconds},
        )

    def normalize_audio(self, input_path: Path, output_path: Path) -> MediaArtifact:
        """Apply EBU R128 loudness normalization to an audio file."""
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(input_path),
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                str(output_path),
            ]
        )
        return self._build_artifact(
            "normalized_audio",
            output_path,
            output_path.suffix.lstrip(".") or "mp3",
        )

    def render_image_audio_video(
        self,
        image_path: Path,
        audio_path: Path,
        output_path: Path,
    ) -> MediaArtifact:
        """Combine a thumbnail/still image and audio track into an MP4 video."""
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._run(
            [
                ffmpeg_bin,
                "-y",
                "-loop",
                "1",
                "-i",
                str(image_path),
                "-i",
                str(audio_path),
                "-c:v",
                "libx264",
                "-tune",
                "stillimage",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-pix_fmt",
                "yuv420p",
                "-shortest",
                str(output_path),
            ]
        )
        return self._build_artifact("rendered_video", output_path, "mp4")

    @staticmethod
    def _format_srt_timestamp(seconds: float) -> str:
        clamped = max(0.0, seconds)
        hours = int(clamped // 3600)
        minutes = int((clamped % 3600) // 60)
        secs = int(clamped % 60)
        millis = round((clamped - int(clamped)) * 1000)
        if millis == 1000:
            secs += 1
            millis = 0
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    @classmethod
    def write_srt_from_segments(
        cls,
        segments: list[TranscriptSegment],
        start_seconds: float,
        end_seconds: float,
        output_path: Path,
    ) -> Path | None:
        """Write an SRT caption file sliced and re-timed relative to `start_seconds`."""
        selected = [
            seg
            for seg in segments
            if seg.start + max(seg.duration, 0.5) >= start_seconds and seg.start <= end_seconds
        ]
        if not selected:
            return None

        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for idx, seg in enumerate(selected, start=1):
            rel_start = max(0.0, seg.start - start_seconds)
            seg_end = seg.start + max(seg.duration, 1.5)
            rel_end = max(rel_start + 0.4, min(end_seconds - start_seconds, seg_end - start_seconds))
            lines.extend(
                [
                    str(idx),
                    f"{cls._format_srt_timestamp(rel_start)} --> {cls._format_srt_timestamp(rel_end)}",
                    seg.text.strip(),
                    "",
                ]
            )
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path

    @staticmethod
    def _escape_ffmpeg_subtitles_path(path: Path) -> str:
        # FFmpeg filtergraph requires forward slashes and escaped drive colons on Windows
        return path.resolve().as_posix().replace(":", "\\:").replace("'", "\\'")

    def get_audio_duration(self, audio_path: Path) -> float:
        """Probe audio duration in seconds (falls back to 10.0s if ffprobe unavailable)."""
        if self.settings.resolve_ffprobe():
            try:
                info = self.probe(audio_path)
                raw = info.get("format", {}).get("duration")
                if raw is not None:
                    return max(1.0, float(raw))
            except (FFmpegNotAvailableError, FFmpegExecutionError, ValueError, json.JSONDecodeError):
                pass
        return 10.0

    def render_faceless_video(
        self,
        image_paths: list[Path],
        audio_path: Path,
        output_path: Path,
        subtitle_path: Path | None = None,
        width: int = 1920,
        height: int = 1080,
    ) -> MediaArtifact:
        """Assemble a 1080p MP4 from one or more visual frames, voiceover audio, and optional SRT captions."""
        if not image_paths:
            raise FFmpegExecutionError("At least one image is required to render faceless video.")
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        duration = self.get_audio_duration(audio_path)
        per_image = max(1.0, duration / len(image_paths))

        cmd: list[str] = [ffmpeg_bin, "-y"]
        for img in image_paths:
            cmd.extend(["-loop", "1", "-t", f"{per_image:.2f}", "-i", str(img)])
        cmd.extend(["-i", str(audio_path)])

        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx in range(len(image_paths)):
            filter_parts.append(
                f"[{idx}:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,format=yuv420p[v{idx}]"
            )
            concat_inputs.append(f"[v{idx}]")

        if len(image_paths) > 1:
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(image_paths)}:v=1:a=0[vbase]"
            )
            video_label = "[vbase]"
        else:
            video_label = "[v0]"

        if subtitle_path and subtitle_path.exists():
            escaped_srt = self._escape_ffmpeg_subtitles_path(subtitle_path)
            filter_parts.append(
                f"{video_label}subtitles='{escaped_srt}':force_style='FontSize=24,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,MarginV=45'[vout]"
            )
            map_video = "[vout]"
        else:
            map_video = video_label

        audio_input_idx = len(image_paths)
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                map_video,
                "-map",
                f"{audio_input_idx}:a",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        self._run(cmd)
        return self._build_artifact(
            "rendered_video",
            output_path,
            "mp4",
            details={"scenes": len(image_paths), "has_subtitles": bool(subtitle_path)},
        )

    def render_vertical_short(
        self,
        input_path: Path,
        output_path: Path,
        start_seconds: float,
        duration_seconds: float,
        subtitle_path: Path | None = None,
    ) -> MediaArtifact:
        """Extract a segment and convert 16:9 video into a 9:16 (1080x1920) vertical Short."""
        ffmpeg_bin = self._require_ffmpeg()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        vf_parts = [
            "split[bg][fg]",
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:5[bgblur]",
            "[fg]scale=1080:-2:force_original_aspect_ratio=decrease[fgscaled]",
            "[bgblur][fgscaled]overlay=(W-w)/2:(H-h)/2[vbase]",
        ]
        if subtitle_path and subtitle_path.exists():
            escaped_srt = self._escape_ffmpeg_subtitles_path(subtitle_path)
            vf_parts.append(
                f"[vbase]subtitles='{escaped_srt}':force_style='FontSize=18,PrimaryColour=&H0000DDFF,OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=120'[vout]"
            )
            map_label = "[vout]"
        else:
            map_label = "[vbase]"

        self._run(
            [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{start_seconds:.2f}",
                "-i",
                str(input_path),
                "-t",
                f"{duration_seconds:.2f}",
                "-filter_complex",
                ";".join(vf_parts),
                "-map",
                map_label,
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return self._build_artifact(
            "short_clip",
            output_path,
            "mp4",
            details={"start_seconds": start_seconds, "duration_seconds": duration_seconds},
        )

    def _build_artifact(
        self,
        kind: str,
        file_path: Path,
        fmt: str,
        details: dict[str, Any] | None = None,
    ) -> MediaArtifact:
        duration: float | None = None
        if self.settings.resolve_ffprobe():
            try:
                info = self.probe(file_path)
                raw_dur = info.get("format", {}).get("duration")
                if raw_dur is not None:
                    duration = float(raw_dur)
            except (FFmpegNotAvailableError, FFmpegExecutionError, ValueError, json.JSONDecodeError) as exc:
                logger.debug("Could not probe media duration for %s: %s", file_path, exc)
        return MediaArtifact(
            kind=kind,
            file_path=str(file_path),
            format=fmt,
            duration_seconds=duration,
            size_bytes=file_path.stat().st_size if file_path.exists() else None,
            details=details or {},
        )
