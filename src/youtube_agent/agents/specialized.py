"""Specialized domain agents encapsulating prompts and structured AI generation."""

from __future__ import annotations

from youtube_agent.models.schemas import (
    SEOPackage,
    ShortClipBatch,
    ShortClipSpec,
    ThumbnailConcept,
    ThumbnailPromptBatch,
    TranscriptData,
    VideoAnalysis,
    VideoMetadata,
    VideoScript,
)
from youtube_agent.services.llm_service import LLMService


class VideoResearchAgent:
    """Analyzes YouTube video metadata and transcripts for content insights."""

    SYSTEM_PROMPT = (
        "You are an expert YouTube content strategist and audience retention analyst. "
        "Analyze the provided video context thoroughly, identify why the hook works or fails, "
        "extract concrete takeaways, spot content gaps, and propose strong follow-up angles."
    )

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def analyze(
        self,
        topic_or_title: str,
        metadata: VideoMetadata | None = None,
        transcript: TranscriptData | None = None,
    ) -> VideoAnalysis:
        parts = [f"Subject / Target: {topic_or_title}"]
        if metadata:
            parts.append(
                f"Video Title: {metadata.title}\n"
                f"Channel: {metadata.channel}\n"
                f"Duration (s): {metadata.duration_seconds}\n"
                f"Views: {metadata.view_count}\n"
                f"Tags: {', '.join(metadata.tags[:15])}\n"
                f"Description:\n{metadata.description[:2500]}"
            )
        if transcript and transcript.full_text:
            excerpt = transcript.full_text[:14000]
            parts.append(f"Transcript ({transcript.language}):\n{excerpt}")
        else:
            parts.append("Transcript: Not available (analyze based on metadata/topic).")

        return self.llm.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt="\n\n".join(parts),
            schema_model=VideoAnalysis,
            temperature=0.3,
        )


class ContentWriterAgent:
    """Writes high-retention YouTube scripts and SEO packaging."""

    SCRIPT_SYSTEM_PROMPT = (
        "You are a senior YouTube scriptwriter and showrunner. Write spoken-word scripts "
        "with pattern interrupts, concrete examples, clear visual B-roll cues, and strong "
        "narrative pacing. Avoid robotic filler and cliché intros."
    )

    SEO_SYSTEM_PROMPT = (
        "You are a YouTube growth and SEO specialist. Craft high-CTR, curiosity-driven "
        "(but honest) titles, search-friendly descriptions, relevant tags, and hashtags."
    )

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def write_script(
        self,
        topic: str,
        duration_minutes: float = 8.0,
        tone: str = "engaging, insightful, and practical",
        audience: str = "curious tech and creator audience",
        analysis: VideoAnalysis | None = None,
        metadata: VideoMetadata | None = None,
    ) -> VideoScript:
        context_lines = [
            f"Topic: {topic}",
            f"Target Duration: ~{duration_minutes:.1f} minutes",
            f"Tone: {tone}",
            f"Target Audience: {audience}",
        ]
        if metadata:
            context_lines.append(f"Reference Video: {metadata.title} by {metadata.channel}")
        if analysis:
            context_lines.append(
                f"Research Summary: {analysis.executive_summary}\n"
                f"Content Gaps / Angles to Emphasize: {', '.join(analysis.content_gaps_and_angles)}"
            )

        return self.llm.generate_structured(
            system_prompt=self.SCRIPT_SYSTEM_PROMPT,
            user_prompt="\n\n".join(context_lines),
            schema_model=VideoScript,
            temperature=0.5,
        )

    def generate_seo(
        self,
        topic: str,
        script: VideoScript | None = None,
        analysis: VideoAnalysis | None = None,
    ) -> SEOPackage:
        lines = [f"Topic: {topic}"]
        if script:
            lines.append(
                f"Working Title: {script.working_title}\n"
                f"Hook: {script.hook}\n"
                f"Sections: {', '.join(s.heading for s in script.sections)}"
            )
        if analysis:
            lines.append(f"Summary: {analysis.executive_summary}")

        return self.llm.generate_structured(
            system_prompt=self.SEO_SYSTEM_PROMPT,
            user_prompt="\n\n".join(lines),
            schema_model=SEOPackage,
            temperature=0.4,
        )


class ThumbnailDirectorAgent:
    """Designs high-CTR YouTube thumbnail concepts and image-generation prompts."""

    SYSTEM_PROMPT = (
        "You are an elite YouTube thumbnail art director (think MrBeast / MKBHD / Veritasium clarity). "
        "Design concepts with instant 1-second readability on mobile, strong focal contrast, "
        "expressive visual storytelling, limited clutter, and bold 2-4 word overlay text options. "
        "Each `image_prompt` must describe lighting, camera angle, composition, subject, mood, "
        "colors, and clean negative space so an AI image generator renders a striking 16:9 image "
        "WITHOUT baking messy text into the prompt."
    )

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def design_concepts(
        self,
        topic: str,
        variations: int = 2,
        style: str | None = None,
        preferred_overlay_text: str | None = None,
        script: VideoScript | None = None,
        analysis: VideoAnalysis | None = None,
    ) -> list[ThumbnailConcept]:
        prompt_parts = [
            f"Create exactly {variations} distinct, high-impact YouTube thumbnail concepts.",
            f"Video Topic: {topic}",
        ]
        if style:
            prompt_parts.append(f"Visual Style Preference: {style}")
        if preferred_overlay_text:
            prompt_parts.append(
                f"Preferred Overlay Text (use or adapt concisely): {preferred_overlay_text}"
            )
        if script:
            prompt_parts.append(f"Video Title: {script.working_title}\nHook: {script.hook}")
        if analysis:
            prompt_parts.append(f"Core Angle: {analysis.executive_summary}")

        batch = self.llm.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_parts),
            schema_model=ThumbnailPromptBatch,
            temperature=0.6,
        )
        concepts = batch.concepts[:variations]
        for idx, concept in enumerate(concepts, start=1):
            concept.variation_index = idx
            if preferred_overlay_text and idx == 1:
                concept.overlay_text = preferred_overlay_text
        return concepts


class ShortsDirectorAgent:
    """Identifies high-retention vertical Short moments from timestamped transcripts."""

    SYSTEM_PROMPT = (
        "You are an expert YouTube Shorts editor specializing in Tech, AI, and Developer education. "
        "Given a timestamped video transcript, identify 1 to 3 self-contained, high-retention moments "
        "(each between 20 and 55 seconds long) that start with a strong hook or insight and make "
        "sense as standalone vertical Shorts. Return exact start_seconds and end_seconds from the transcript."
    )

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def select_clips(
        self,
        transcript: TranscriptData,
        max_clips: int = 2,
        metadata: VideoMetadata | None = None,
    ) -> list[ShortClipSpec]:
        lines = [f"Select up to {max_clips} viral Short clips (20-55s each)."]
        if metadata:
            lines.append(f"Video Title: {metadata.title} (Total Duration: {metadata.duration_seconds}s)")

        timestamped = "\n".join(
            f"[{seg.start:.1f}s - {seg.start + seg.duration:.1f}s] {seg.text}"
            for seg in transcript.segments[:250]
        )
        lines.append(f"Timestamped Transcript:\n{timestamped[:14000]}")

        batch = self.llm.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt="\n\n".join(lines),
            schema_model=ShortClipBatch,
            temperature=0.3,
        )
        clips = batch.clips[:max_clips]
        for idx, clip in enumerate(clips, start=1):
            clip.clip_index = idx
            if clip.end_seconds <= clip.start_seconds:
                clip.end_seconds = clip.start_seconds + 30.0
        return clips
