"""AI analysis, scriptwriting, SEO, and thumbnail generation tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from youtube_agent.agents.specialized import (
    ContentWriterAgent,
    ThumbnailDirectorAgent,
    VideoResearchAgent,
)
from youtube_agent.tools.base import BaseTool, ToolContext, ToolResult


class AnalyzeVideoContentTool(BaseTool):
    name = "analyze_video_content"
    description = (
        "Analyze extracted video metadata/transcript or topic using AI to produce a structured "
        "executive summary, takeaways, hooks, content gaps, and follow-up ideas."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "focus_topic": {
                    "type": "string",
                    "description": "Optional topic or angle override for the analysis.",
                }
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        topic = (
            kwargs.get("focus_topic")
            or (ctx.state.metadata.title if ctx.state.metadata else None)
            or ctx.state.input_value
        )
        agent = VideoResearchAgent(ctx.llm)
        analysis = agent.analyze(
            topic_or_title=topic,
            metadata=ctx.state.metadata,
            transcript=ctx.state.transcript,
        )
        ctx.state.analysis = analysis
        json_path, md_path = ctx.storage.save_analysis(Path(ctx.state.project_dir), analysis)
        return ToolResult(
            success=True,
            summary=f"Generated analysis for '{analysis.core_topic}'.",
            data={"core_topic": analysis.core_topic, "md_path": str(md_path), "json_path": str(json_path)},
        )


class GenerateScriptTool(BaseTool):
    name = "generate_script"
    description = (
        "Generate a structured, high-retention YouTube video script with hook, sections, "
        "visual cues, CTA, and B-roll checklist, saving script.md and script.json."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic or title for the script."},
                "duration_minutes": {"type": "number", "description": "Target runtime in minutes."},
                "tone": {"type": "string", "description": "Desired script tone."},
                "audience": {"type": "string", "description": "Target viewer persona."},
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        topic = (
            kwargs.get("topic")
            or (ctx.state.analysis.core_topic if ctx.state.analysis else None)
            or (ctx.state.metadata.title if ctx.state.metadata else None)
            or ctx.state.input_value
        )
        duration = float(kwargs.get("duration_minutes", 8.0))
        tone = str(kwargs.get("tone") or "engaging, insightful, and practical")
        audience = str(
            kwargs.get("audience")
            or (ctx.state.analysis.target_audience if ctx.state.analysis else "tech and creator audience")
        )
        agent = ContentWriterAgent(ctx.llm)
        script = agent.write_script(
            topic=topic,
            duration_minutes=duration,
            tone=tone,
            audience=audience,
            analysis=ctx.state.analysis,
            metadata=ctx.state.metadata,
        )
        ctx.state.script = script
        json_path, md_path = ctx.storage.save_script(Path(ctx.state.project_dir), script)
        return ToolResult(
            success=True,
            summary=f"Generated script '{script.working_title}' ({len(script.sections)} sections).",
            data={"working_title": script.working_title, "md_path": str(md_path), "json_path": str(json_path)},
        )


class GenerateSEOTool(BaseTool):
    name = "generate_seo_metadata"
    description = (
        "Generate optimized YouTube title options, description, tags, hashtags, and pinned "
        "comment ideas, saving seo.md and seo.json."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topic or video focus."}
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        topic = (
            kwargs.get("topic")
            or (ctx.state.script.working_title if ctx.state.script else None)
            or (ctx.state.metadata.title if ctx.state.metadata else None)
            or ctx.state.input_value
        )
        agent = ContentWriterAgent(ctx.llm)
        seo = agent.generate_seo(
            topic=topic,
            script=ctx.state.script,
            analysis=ctx.state.analysis,
        )
        ctx.state.seo = seo
        json_path, md_path = ctx.storage.save_seo(Path(ctx.state.project_dir), seo)
        return ToolResult(
            success=True,
            summary=f"Generated {len(seo.title_options)} title options and {len(seo.tags)} SEO tags.",
            data={"titles": seo.title_options, "md_path": str(md_path), "json_path": str(json_path)},
        )


class CraftThumbnailPromptsTool(BaseTool):
    name = "craft_thumbnail_prompts"
    description = (
        "Design professional YouTube thumbnail concepts with visual hierarchy, color palette, "
        "overlay text, and image-generation prompts, saving thumbnail_prompts.json."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Video topic or title."},
                "variations": {"type": "integer", "description": "Number of thumbnail variations (1-4)."},
                "style": {"type": "string", "description": "Optional visual style directive."},
                "overlay_text": {"type": "string", "description": "Optional short overlay text."},
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        topic = (
            kwargs.get("topic")
            or (ctx.state.script.working_title if ctx.state.script else None)
            or (ctx.state.metadata.title if ctx.state.metadata else None)
            or ctx.state.input_value
        )
        variations = max(1, min(4, int(kwargs.get("variations", 2))))
        style = kwargs.get("style")
        overlay_text = kwargs.get("overlay_text")

        director = ThumbnailDirectorAgent(ctx.llm)
        concepts = director.design_concepts(
            topic=topic,
            variations=variations,
            style=style,
            preferred_overlay_text=overlay_text,
            script=ctx.state.script,
            analysis=ctx.state.analysis,
        )
        ctx.state.thumbnail_concepts = concepts
        saved_path = ctx.storage.save_thumbnail_concepts(Path(ctx.state.project_dir), concepts)
        return ToolResult(
            success=True,
            summary=f"Crafted {len(concepts)} thumbnail concept(s).",
            data={
                "count": len(concepts),
                "concepts": [c.concept_name for c in concepts],
                "path": str(saved_path),
            },
        )


class GenerateThumbnailImageTool(BaseTool):
    name = "generate_thumbnail_image"
    description = (
        "Generate real thumbnail image files locally via the configured image-generation API "
        "(Gemini/Imagen or OpenAI) for all crafted thumbnail concepts, with optional Pillow text overlay."
    )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "apply_text_overlay": {
                    "type": "boolean",
                    "description": "Whether to render bold YouTube text overlay on the image.",
                },
                "variation_index": {
                    "type": "integer",
                    "description": "Optional 1-based variation index; if omitted, generates all concepts.",
                },
            },
            "required": [],
        }

    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        if not ctx.state.thumbnail_concepts:
            return ToolResult(
                success=False,
                summary="No thumbnail concepts found. Run craft_thumbnail_prompts first.",
                error="Missing thumbnail_concepts in workflow state.",
            )

        apply_overlay = bool(kwargs.get("apply_text_overlay", True))
        target_idx = kwargs.get("variation_index")

        concepts = ctx.state.thumbnail_concepts
        if target_idx is not None:
            concepts = [c for c in concepts if c.variation_index == int(target_idx)]
            if not concepts:
                return ToolResult(
                    success=False,
                    summary=f"Thumbnail variation {target_idx} not found.",
                    error=f"Variation {target_idx} does not exist.",
                )

        thumbs_dir = Path(ctx.state.project_dir) / "thumbnails"
        generated = []
        for concept in concepts:
            try:
                thumb = ctx.image.generate_thumbnail(
                    concept=concept,
                    thumbnails_dir=thumbs_dir,
                    apply_text_overlay=apply_overlay,
                )
            except Exception as exc:
                # Fallback to local typographic visual card if cloud image API is rate-limited (429) or unconfigured
                raw_path = thumbs_dir / f"thumbnail_v{concept.variation_index}_raw.png"
                final_path = thumbs_dir / f"thumbnail_v{concept.variation_index}.png"
                ctx.image.compositor.create_slide_card(
                    output_path=final_path,
                    heading=concept.overlay_text or concept.concept_name,
                    subtext=concept.visual_hierarchy[:100],
                    badge=concept.concept_name[:32],
                )
                if not raw_path.exists():
                    import shutil
                    shutil.copyfile(final_path, raw_path)
                from youtube_agent.models.schemas import GeneratedThumbnail
                thumb = GeneratedThumbnail(
                    variation_index=concept.variation_index,
                    concept_name=concept.concept_name,
                    provider="local-card-fallback",
                    model="pillow-compositor",
                    prompt_used=concept.image_prompt,
                    overlay_text=concept.overlay_text,
                    raw_image_path=str(raw_path),
                    final_image_path=str(final_path),
                )
                ctx.state.errors.append(f"AI image API limited ({exc}); generated local visual card.")
            ctx.state.thumbnails.append(thumb)
            generated.append(thumb.final_image_path)

        return ToolResult(
            success=True,
            summary=f"Generated {len(generated)} thumbnail image(s): {', '.join(generated)}",
            data={"paths": generated},
        )
