"""Text, URL, and JSON parsing utilities."""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

_YOUTUBE_DOMAINS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "music.youtube.com",
}

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def is_youtube_url(value: str) -> bool:
    """Return True if the input string looks like a YouTube video URL."""
    return extract_video_id(value) is not None


def extract_video_id(value: str) -> str | None:
    """Extract an 11-character YouTube video ID from standard URLs, shorts, or youtu.be links."""
    candidate = value.strip()
    if not candidate:
        return None

    if "://" not in candidate:
        return None

    parsed = urlparse(candidate)
    host = parsed.netloc.lower().split(":")[0]
    if host not in _YOUTUBE_DOMAINS:
        return None

    if host.endswith("youtu.be"):
        video_id = parsed.path.lstrip("/").split("/")[0]
        return video_id if _VIDEO_ID_RE.match(video_id) else None

    query_id = parse_qs(parsed.query).get("v", [None])[0]
    if query_id and _VIDEO_ID_RE.match(query_id):
        return query_id

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"} and _VIDEO_ID_RE.match(parts[1]):
        return parts[1]

    return None


def slugify(text: str, max_length: int = 60) -> str:
    """Convert arbitrary topic or title text into a filesystem-safe slug."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"https?://\S+", "", cleaned) if len(cleaned) > 80 else cleaned
    cleaned = re.sub(r"[^a-z0-9]+", "-", cleaned)
    cleaned = cleaned.strip("-")
    if not cleaned:
        cleaned = "youtube-project"
    return cleaned[:max_length].rstrip("-")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, stripping markdown code fences if present."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Unable to extract a valid JSON object from model response.")
