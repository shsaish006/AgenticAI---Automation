"""YouTube metadata, transcript extraction, and media download service."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yt_dlp

from youtube_agent.models.schemas import (
    MediaArtifact,
    TranscriptData,
    TranscriptSegment,
    VideoMetadata,
)
from youtube_agent.utils.logging import get_logger
from youtube_agent.utils.text import extract_video_id

logger = get_logger("services.youtube")


class YouTubeServiceError(RuntimeError):
    """Raised when YouTube metadata, transcript, or download operations fail."""


class YouTubeService:
    """Wrapper over yt-dlp and youtube-transcript-api with clean fallbacks."""

    def fetch_metadata(self, url: str) -> VideoMetadata:
        """Extract metadata for a YouTube URL without downloading the video."""
        video_id = extract_video_id(url)
        if not video_id:
            raise YouTubeServiceError(f"Invalid YouTube URL: {url}")

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "nocheckcertificate": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as exc:
            raise YouTubeServiceError(f"Failed to fetch YouTube metadata: {exc}") from exc

        if not info:
            raise YouTubeServiceError("yt-dlp returned empty video info.")

        return VideoMetadata(
            video_id=info.get("id") or video_id,
            url=info.get("webpage_url") or url,
            title=info.get("title") or f"YouTube Video {video_id}",
            channel=info.get("channel") or info.get("uploader") or "Unknown",
            channel_id=info.get("channel_id"),
            duration_seconds=info.get("duration"),
            view_count=info.get("view_count"),
            like_count=info.get("like_count"),
            upload_date=info.get("upload_date"),
            description=info.get("description") or "",
            tags=list(info.get("tags") or []),
            categories=list(info.get("categories") or []),
            thumbnail_url=info.get("thumbnail"),
        )

    def extract_transcript(
        self, url: str, languages: tuple[str, ...] = ("en", "en-US", "en-GB")
    ) -> TranscriptData:
        """Extract transcript via youtube-transcript-api, falling back to yt-dlp subtitles."""
        video_id = extract_video_id(url)
        if not video_id:
            raise YouTubeServiceError(f"Invalid YouTube URL: {url}")

        # Primary strategy: youtube-transcript-api (supports both 0.6.x and 1.x APIs)
        try:
            return self._extract_via_transcript_api(video_id, languages)
        except Exception as primary_exc:
            logger.debug(
                "youtube-transcript-api failed for %s (%s); trying yt-dlp subtitle fallback.",
                video_id,
                primary_exc,
            )

        # Fallback strategy: yt-dlp subtitle extraction
        try:
            return self._extract_via_ytdlp_subtitles(url, video_id, languages)
        except Exception as fallback_exc:
            raise YouTubeServiceError(
                f"Could not extract transcript for {video_id}. "
                f"Subtitles may be disabled or unavailable. Details: {fallback_exc}"
            ) from fallback_exc

    def _extract_via_transcript_api(
        self, video_id: str, languages: tuple[str, ...]
    ) -> TranscriptData:
        from youtube_transcript_api import YouTubeTranscriptApi

        is_generated = False
        chosen_lang = languages[0]

        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            # youtube-transcript-api 0.6.x
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
            try:
                transcript_obj = transcript_list.find_transcript(list(languages))
            except Exception as exc:
                available = list(transcript_list)
                if not available:
                    raise YouTubeServiceError("No transcripts listed.") from exc
                transcript_obj = available[0]
            raw_segments = transcript_obj.fetch()
            is_generated = bool(getattr(transcript_obj, "is_generated", False))
            chosen_lang = getattr(transcript_obj, "language_code", chosen_lang)
        else:
            # youtube-transcript-api >= 1.0
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=list(languages))
            raw_segments = [
                {"start": s.start, "duration": s.duration, "text": s.text} for s in fetched
            ]
            is_generated = bool(getattr(fetched, "is_generated", False))
            chosen_lang = getattr(fetched, "language_code", chosen_lang)

        segments = [
            TranscriptSegment(
                start=float(item.get("start", 0.0)),
                duration=float(item.get("duration", 0.0)),
                text=str(item.get("text", "")).replace("\n", " ").strip(),
            )
            for item in raw_segments
            if str(item.get("text", "")).strip()
        ]
        full_text = " ".join(seg.text for seg in segments)
        return TranscriptData(
            video_id=video_id,
            language=chosen_lang,
            is_generated=is_generated,
            source="youtube-transcript-api",
            segments=segments,
            full_text=full_text,
        )

    def _extract_via_ytdlp_subtitles(
        self, url: str, video_id: str, languages: tuple[str, ...]
    ) -> TranscriptData:
        import httpx

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "noplaylist": True,
            "nocheckcertificate": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        if not info:
            raise YouTubeServiceError("Empty yt-dlp response while probing subtitles.")

        subtitles = info.get("subtitles") or {}
        auto_captions = info.get("automatic_captions") or {}

        selected_tracks = None
        chosen_lang = languages[0]
        is_generated = False

        for source_dict, generated_flag in ((subtitles, False), (auto_captions, True)):
            for lang in languages:
                if source_dict.get(lang):
                    selected_tracks = source_dict[lang]
                    chosen_lang = lang
                    is_generated = generated_flag
                    break
            if selected_tracks:
                break

        if not selected_tracks and auto_captions:
            first_lang = next(iter(auto_captions))
            selected_tracks = auto_captions[first_lang]
            chosen_lang = first_lang
            is_generated = True

        if not selected_tracks:
            raise YouTubeServiceError("No manual or automatic captions found via yt-dlp.")

        # Prefer json3 or vtt
        track = next(
            (t for t in selected_tracks if t.get("ext") == "json3"),
            next((t for t in selected_tracks if t.get("ext") == "vtt"), selected_tracks[0]),
        )
        track_url = track.get("url")
        if not track_url:
            raise YouTubeServiceError("Subtitle track missing download URL.")

        resp = httpx.get(track_url, timeout=20.0, follow_redirects=True)
        resp.raise_for_status()

        if track.get("ext") == "json3":
            segments = self._parse_json3_subtitles(resp.text)
        else:
            segments = self._parse_vtt_subtitles(resp.text)

        if not segments:
            raise YouTubeServiceError("Subtitle track contained no readable text.")

        return TranscriptData(
            video_id=video_id,
            language=chosen_lang,
            is_generated=is_generated,
            source="yt-dlp-subtitles",
            segments=segments,
            full_text=" ".join(seg.text for seg in segments),
        )

    @staticmethod
    def _parse_json3_subtitles(payload: str) -> list[TranscriptSegment]:
        data = json.loads(payload)
        segments: list[TranscriptSegment] = []
        for event in data.get("events", []):
            segs = event.get("segs") or []
            text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
            if not text:
                continue
            start_ms = event.get("tStartMs", 0)
            dur_ms = event.get("dDurationMs", 0)
            segments.append(
                TranscriptSegment(
                    start=start_ms / 1000.0,
                    duration=dur_ms / 1000.0,
                    text=text,
                )
            )
        return segments

    @staticmethod
    def _parse_vtt_subtitles(vtt_text: str) -> list[TranscriptSegment]:
        timestamp_re = re.compile(
            r"(?P<start>\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(?P<end>\d{2}:\d{2}:\d{2}\.\d{3})"
        )
        tag_re = re.compile(r"<[^>]+>")

        def to_seconds(ts: str) -> float:
            h, m, s = ts.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)

        segments: list[TranscriptSegment] = []
        lines = vtt_text.splitlines()
        idx = 0
        last_text = ""
        while idx < len(lines):
            match = timestamp_re.search(lines[idx])
            if not match:
                idx += 1
                continue
            start_s = to_seconds(match.group("start"))
            end_s = to_seconds(match.group("end"))
            idx += 1
            cue_lines: list[str] = []
            while idx < len(lines) and lines[idx].strip():
                cleaned = tag_re.sub("", lines[idx]).strip()
                if cleaned:
                    cue_lines.append(cleaned)
                idx += 1
            text = " ".join(cue_lines).strip()
            if text and text != last_text:
                segments.append(
                    TranscriptSegment(
                        start=start_s,
                        duration=max(0.0, end_s - start_s),
                        text=text,
                    )
                )
                last_text = text
            idx += 1
        return segments

    def download_media(
        self,
        url: str,
        media_dir: Path,
        audio_only: bool = False,
        max_height: int = 720,
    ) -> MediaArtifact:
        """Download video or audio from YouTube into `media_dir`."""
        video_id = extract_video_id(url)
        if not video_id:
            raise YouTubeServiceError(f"Invalid YouTube URL: {url}")

        media_dir.mkdir(parents=True, exist_ok=True)
        outtmpl = str(media_dir / f"{video_id}.%(ext)s")

        if audio_only:
            fmt = "bestaudio/best"
            kind = "source_audio"
        else:
            fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"
            kind = "source_video"

        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "format": fmt,
            "outtmpl": outtmpl,
            "noplaylist": True,
            "nocheckcertificate": True,
            "merge_output_format": "mp4" if not audio_only else None,
        }
        # Remove None values
        ydl_opts = {k: v for k, v in ydl_opts.items() if v is not None}

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                downloaded_path = Path(ydl.prepare_filename(info))
                if not audio_only and not downloaded_path.exists():
                    mp4_candidate = downloaded_path.with_suffix(".mp4")
                    if mp4_candidate.exists():
                        downloaded_path = mp4_candidate
        except Exception as exc:
            raise YouTubeServiceError(f"Media download failed: {exc}") from exc

        if not downloaded_path.exists():
            # Locate newest matching file by video_id
            candidates = sorted(
                media_dir.glob(f"{video_id}.*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise YouTubeServiceError("yt-dlp completed but output file was not found.")
            downloaded_path = candidates[0]

        return MediaArtifact(
            kind=kind,
            file_path=str(downloaded_path),
            format=downloaded_path.suffix.lstrip(".") or "unknown",
            duration_seconds=float(info.get("duration")) if info and info.get("duration") else None,
            size_bytes=downloaded_path.stat().st_size,
            details={"video_id": video_id, "audio_only": audio_only},
        )
