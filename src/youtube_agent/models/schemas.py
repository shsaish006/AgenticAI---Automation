"""Core Pydantic data models for videos, generated assets, and agentic workflows."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class InputType(StrEnum):
    URL = "url"
    TOPIC = "topic"


class WorkflowStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoMetadata(BaseModel):
    """Structured metadata extracted from a YouTube video."""

    video_id: str
    url: str
    title: str
    channel: str = "Unknown"
    channel_id: str | None = None
    duration_seconds: int | None = None
    view_count: int | None = None
    like_count: int | None = None
    upload_date: str | None = None
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    thumbnail_url: str | None = None


class TranscriptSegment(BaseModel):
    """Single timestamped transcript snippet."""

    start: float
    duration: float = 0.0
    text: str


class TranscriptData(BaseModel):
    """Complete transcript payload for a YouTube video."""

    video_id: str
    language: str = "en"
    is_generated: bool = False
    source: str = "youtube-transcript-api"
    segments: list[TranscriptSegment] = Field(default_factory=list)
    full_text: str = ""


class VideoAnalysis(BaseModel):
    """AI-generated strategic analysis and content breakdown."""

    executive_summary: str
    core_topic: str
    target_audience: str
    tone_and_style: str
    key_takeaways: list[str] = Field(default_factory=list)
    hooks_and_retention_patterns: list[str] = Field(default_factory=list)
    content_gaps_and_angles: list[str] = Field(default_factory=list)
    recommended_chapters: list[str] = Field(default_factory=list)
    next_video_ideas: list[str] = Field(default_factory=list)


class ScriptSection(BaseModel):
    """Individual section of a YouTube video script."""

    heading: str
    duration_seconds: int = 60
    narration: str
    visual_cue: str = ""
    on_screen_text: str = ""


class VideoScript(BaseModel):
    """Structured production-ready YouTube video script."""

    topic: str
    working_title: str
    target_audience: str
    tone: str
    estimated_duration_minutes: float = 8.0
    hook: str
    intro: str
    sections: list[ScriptSection] = Field(default_factory=list)
    outro_cta: str
    b_roll_checklist: list[str] = Field(default_factory=list)


class SEOPackage(BaseModel):
    """YouTube packaging and discoverability assets."""

    title_options: list[str] = Field(default_factory=list)
    description: str
    tags: list[str] = Field(default_factory=list)
    hashtags: list[str] = Field(default_factory=list)
    pinned_comment: str = ""


class ThumbnailConcept(BaseModel):
    """Art direction and prompt specification for a thumbnail variation."""

    variation_index: int = 1
    concept_name: str
    visual_hierarchy: str
    color_palette: str
    subject_and_emotion: str
    background_scene: str
    overlay_text: str = ""
    image_prompt: str
    negative_prompt: str = (
        "blurry, low quality, cluttered, unreadable text, watermark, distorted hands, cropped face"
    )


class ThumbnailPromptBatch(BaseModel):
    """Container model for structured thumbnail prompt generation."""

    concepts: list[ThumbnailConcept] = Field(default_factory=list)


class GeneratedThumbnail(BaseModel):
    """Saved local thumbnail output produced by an image-generation provider."""

    variation_index: int
    concept_name: str
    provider: str
    model: str
    prompt_used: str
    overlay_text: str = ""
    raw_image_path: str
    final_image_path: str
    width: int = 1280
    height: int = 720


class MediaArtifact(BaseModel):
    """Downloaded or FFmpeg-processed audio/video artifact."""

    kind: str  # e.g., "source_video", "extracted_audio", "trimmed_clip", "rendered_video", "short_clip"
    file_path: str
    format: str
    duration_seconds: float | None = None
    size_bytes: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class VoiceoverArtifact(BaseModel):
    """Synthesized narration audio and optional timed subtitle file."""

    script_title: str
    provider: str
    voice: str
    audio_path: str
    subtitle_path: str | None = None
    duration_seconds: float | None = None


class ShortClipSpec(BaseModel):
    """AI-selected vertical Short segment derived from a source video transcript."""

    clip_index: int = 1
    hook_title: str
    start_seconds: float
    end_seconds: float
    reason: str
    caption_hook: str = ""


class ShortClipBatch(BaseModel):
    """Container for AI-selected Short clip timestamps."""

    clips: list[ShortClipSpec] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    """Audit record for a single agent tool invocation."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    output_summary: str
    error: str | None = None
    duration_ms: int = 0
    timestamp: datetime = Field(default_factory=utc_now)


class WorkflowState(BaseModel):
    """Complete mutable state for a YouTube Agent run & project."""

    run_id: str
    project_slug: str
    project_dir: str
    input_value: str
    input_type: InputType
    goal: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    current_step: int = 0
    max_steps: int = 12
    steps_completed: list[str] = Field(default_factory=list)
    history: list[ToolCallRecord] = Field(default_factory=list)

    metadata: VideoMetadata | None = None
    transcript: TranscriptData | None = None
    analysis: VideoAnalysis | None = None
    script: VideoScript | None = None
    seo: SEOPackage | None = None
    thumbnail_concepts: list[ThumbnailConcept] = Field(default_factory=list)
    thumbnails: list[GeneratedThumbnail] = Field(default_factory=list)
    voiceover: VoiceoverArtifact | None = None
    short_clips: list[ShortClipSpec] = Field(default_factory=list)
    media_artifacts: list[MediaArtifact] = Field(default_factory=list)

    final_summary: str = ""
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
