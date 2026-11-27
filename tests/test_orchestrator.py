"""End-to-end tests for OrchestratorAgent and WorkflowEngine with mocked external APIs."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from youtube_agent.models.schemas import (
    ScriptSection,
    SEOPackage,
    ThumbnailConcept,
    ThumbnailPromptBatch,
    VideoAnalysis,
    VideoMetadata,
    VideoScript,
    WorkflowStatus,
)
from youtube_agent.services.image_service import ImageGenerationService
from youtube_agent.services.llm_service import AgentDecision
from youtube_agent.services.youtube_service import YouTubeServiceError
from youtube_agent.utils.config import Settings
from youtube_agent.workflows.engine import WorkflowEngine


class FakeYouTubeService:
    """Stub YouTubeService simulating metadata success and disabled captions."""

    def fetch_metadata(self, url: str) -> VideoMetadata:
        return VideoMetadata(
            video_id="dQw4w9WgXcQ",
            url=url,
            title="Agentic Workflows Explained",
            channel="Dev Channel",
            duration_seconds=420,
            description="Deep dive into tool-calling agents.",
            tags=["agents", "python"],
        )

    def extract_transcript(self, url: str) -> Any:
        raise YouTubeServiceError("Transcripts are disabled for this video.")


class FakeLLMService:
    """Scripted LLMService that tests orchestrator planning and failure adaptation."""

    def __init__(self) -> None:
        self.plan_step = 0

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[Any],
        temperature: float = 0.3,
    ) -> Any:
        if schema_model is VideoAnalysis:
            return VideoAnalysis(
                executive_summary="Explains ReAct loops and tool registries.",
                core_topic="Agentic Workflows",
                target_audience="Python developers",
                tone_and_style="Clear and technical",
                key_takeaways=["Use structured schemas", "Persist state"],
                content_gaps_and_angles=["Show real CLI error recovery"],
            )
        if schema_model is VideoScript:
            return VideoScript(
                topic="Agentic Workflows",
                working_title="Build Autonomous CLI Agents in Python",
                target_audience="Python developers",
                tone="Practical",
                estimated_duration_minutes=8.0,
                hook="Most AI scripts break on the first API error.",
                intro="Today we build a resilient tool-calling agent.",
                sections=[ScriptSection(heading="Tool Registry", narration="Define typed tools.")],
                outro_cta="Check the repo in the description.",
            )
        if schema_model is SEOPackage:
            return SEOPackage(
                title_options=["Build Autonomous CLI Agents in Python"],
                description="Step-by-step agentic CLI architecture.",
                tags=["python", "ai agents", "cli"],
                hashtags=["#python", "#aiagents"],
            )
        if schema_model is ThumbnailPromptBatch:
            return ThumbnailPromptBatch(
                concepts=[
                    ThumbnailConcept(
                        variation_index=1,
                        concept_name="Autonomous Loop",
                        visual_hierarchy="Left developer, right glowing agent graph",
                        color_palette="Electric blue and yellow",
                        subject_and_emotion="Confident engineer",
                        background_scene="Dark workstation",
                        overlay_text="REAL AI AGENT",
                        image_prompt="Developer pointing at holographic workflow graph",
                    )
                ]
            )
        raise AssertionError(f"Unexpected schema requested: {schema_model}")

    def plan_next_action(
        self,
        system_prompt: str,
        context_prompt: str,
        tool_schemas: list[dict[str, Any]],
    ) -> AgentDecision:
        sequence = [
            AgentDecision("Fetch metadata", "tool_call", "fetch_video_metadata", {}),
            AgentDecision("Try transcript", "tool_call", "extract_transcript", {}),
            # Notice extract_transcript fails; orchestrator feeds error back and continues!
            AgentDecision("Analyze from metadata", "tool_call", "analyze_video_content", {}),
            AgentDecision("Write script", "tool_call", "generate_script", {}),
            AgentDecision("Generate SEO", "tool_call", "generate_seo_metadata", {}),
            AgentDecision("Craft thumbnail prompt", "tool_call", "craft_thumbnail_prompts", {"variations": 1}),
            AgentDecision("Render thumbnail image", "tool_call", "generate_thumbnail_image", {"apply_text_overlay": True}),
            AgentDecision(
                "All requested assets produced.",
                "finish",
                final_response="Produced analysis, script, SEO package, and 1280x720 thumbnail.",
            ),
        ]
        decision = sequence[self.plan_step]
        self.plan_step += 1
        return decision


def test_autonomous_workflow_recovers_from_transcript_failure(tmp_path: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (800, 450), color=(40, 20, 90)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"predictions": [{"bytesBase64Encoded": png_b64}]})
        )
    )
    settings = Settings(
        output_dir=tmp_path / "outputs",
        database_path=tmp_path / "outputs" / "youtube_agent.db",
        gemini_api_key="fake-key",
        image_provider="gemini",
        gemini_image_model="imagen-3.0-generate-002",
        _env_file=None,
    )
    engine = WorkflowEngine(
        settings=settings,
        youtube=FakeYouTubeService(),  # type: ignore[arg-type]
        llm=FakeLLMService(),  # type: ignore[arg-type]
        image=ImageGenerationService(settings, client=client),
    )

    state = engine.run_autonomous("https://www.youtube.com/watch?v=dQw4w9WgXcQ", variations=1)

    assert state.status == WorkflowStatus.COMPLETED
    assert state.metadata is not None
    assert state.transcript is None  # Failed gracefully
    assert state.analysis is not None
    assert state.script is not None
    assert state.seo is not None
    assert len(state.thumbnails) == 1

    project_dir = Path(state.project_dir)
    assert (project_dir / "metadata.json").exists()
    assert (project_dir / "analysis.md").exists()
    assert (project_dir / "script.md").exists()
    assert (project_dir / "seo.md").exists()
    assert (project_dir / "thumbnails" / "thumbnail_v1.png").exists()
    assert (project_dir / "workflow_state.json").exists()

    persisted = engine.state_store.get_run(state.run_id)
    assert persisted is not None
    assert persisted.status == WorkflowStatus.COMPLETED
    assert len(persisted.history) == 7
