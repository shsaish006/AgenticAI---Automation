"""Workflow engine coordinating autonomous runs and targeted CLI pipelines."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from youtube_agent.agents.orchestrator import OrchestratorAgent
from youtube_agent.models.schemas import InputType, WorkflowState, WorkflowStatus, utc_now
from youtube_agent.services.ffmpeg_service import FFmpegService
from youtube_agent.services.image_service import ImageGenerationService
from youtube_agent.services.llm_service import LLMService
from youtube_agent.services.storage import ProjectStorage, StateStore
from youtube_agent.services.tts_service import TTSService
from youtube_agent.services.youtube_service import YouTubeService
from youtube_agent.tools.base import ToolContext, ToolResult
from youtube_agent.tools.registry import build_default_registry
from youtube_agent.utils.config import Settings
from youtube_agent.utils.text import extract_video_id, is_youtube_url


class WorkflowEngine:
    """High-level coordinator used by the CLI to execute agentic and targeted workflows."""

    def __init__(
        self,
        settings: Settings,
        youtube: YouTubeService | None = None,
        llm: LLMService | None = None,
        image: ImageGenerationService | None = None,
        ffmpeg: FFmpegService | None = None,
        tts: TTSService | None = None,
        storage: ProjectStorage | None = None,
        state_store: StateStore | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage or ProjectStorage(settings.output_dir)
        self.state_store = state_store or StateStore(settings.database_path)
        self.youtube = youtube or YouTubeService()
        self.llm = llm or LLMService(settings)
        self.image = image or ImageGenerationService(settings)
        self.ffmpeg = ffmpeg or FFmpegService(settings)
        self.tts = tts or TTSService(settings)
        self.registry = build_default_registry()

    def _create_state(
        self,
        input_value: str,
        goal: str,
        project_name: str | None = None,
        max_steps: int | None = None,
    ) -> WorkflowState:
        is_url = is_youtube_url(input_value)
        input_type = InputType.URL if is_url else InputType.TOPIC
        default_slug = (
            f"video-{extract_video_id(input_value)}"
            if is_url
            else input_value
        )
        slug, project_dir = self.storage.ensure_project_dir(project_name or default_slug)
        state = WorkflowState(
            run_id=uuid.uuid4().hex[:12],
            project_slug=slug,
            project_dir=str(project_dir),
            input_value=input_value,
            input_type=input_type,
            goal=goal,
            max_steps=max_steps or self.settings.max_agent_steps,
        )
        self._persist(state)
        return state

    def _build_context(self, state: WorkflowState) -> ToolContext:
        return ToolContext(
            settings=self.settings,
            state=state,
            storage=self.storage,
            youtube=self.youtube,
            llm=self.llm,
            image=self.image,
            ffmpeg=self.ffmpeg,
            tts=self.tts,
        )

    def _persist(self, state: WorkflowState) -> None:
        state.updated_at = utc_now()
        self.storage.save_workflow_state(state)
        self.state_store.save_state(state)

    def create_project(self, topic_or_name: str) -> WorkflowState:
        """Initialize an organized project workspace and database record."""
        state = self._create_state(
            input_value=topic_or_name,
            goal=f"Initialize project workspace for '{topic_or_name}'",
            project_name=topic_or_name,
        )
        state.status = WorkflowStatus.COMPLETED
        state.final_summary = f"Project '{state.project_slug}' initialized at {state.project_dir}"
        self._persist(state)
        return state

    def run_autonomous(
        self,
        topic_or_url: str,
        variations: int = 2,
        apply_overlay: bool = True,
        include_media: bool = False,
        render_video: bool = False,
        create_shorts: bool = False,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Run the full LLM-orchestrated agentic workflow from a URL or topic."""
        extras: list[str] = []
        if render_video:
            extras.append(
                "Synthesize TTS voiceover (`generate_voiceover`) and render a 1080p MP4 faceless video (`render_faceless_video`)."
            )
        if create_shorts and is_youtube_url(topic_or_url):
            extras.append("Create 9:16 vertical Shorts clips (`create_youtube_shorts`).")
        if include_media and is_youtube_url(topic_or_url):
            extras.append("Also download the source media and extract an MP3 audio track using FFmpeg.")
        if not extras:
            extras.append("Do NOT download or render video/audio files.")

        goal = (
            f"Complete end-to-end YouTube content automation for '{topic_or_url}' "
            f"(channel niche: {self.settings.default_channel_niche}). "
            f"Produce research analysis, a full script, SEO metadata, "
            f"{variations} thumbnail concept(s), and generate real thumbnail image(s) "
            f"(apply_text_overlay={apply_overlay}). {' '.join(extras)}"
        )
        state = self._create_state(topic_or_url, goal=goal, project_name=project_name)
        ctx = self._build_context(state)
        orchestrator = OrchestratorAgent(
            registry=self.registry,
            state_store=self.state_store,
            progress_hook=progress_hook,
        )
        return orchestrator.run(state, ctx)

    def analyze_video(
        self,
        url: str,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Extract metadata & transcript for a URL and run AI content analysis."""
        state = self._create_state(
            url,
            goal=f"Analyze YouTube video {url}",
            project_name=project_name,
        )
        return self._run_tool_sequence(
            state,
            [
                ("fetch_video_metadata", {"url": url}, True),
                ("extract_transcript", {"url": url}, False),  # optional if captions disabled
                ("analyze_video_content", {}, True),
            ],
            progress_hook=progress_hook,
        )

    def generate_script(
        self,
        topic: str,
        duration_minutes: float = 8.0,
        tone: str = "engaging, insightful, and practical",
        audience: str = "general tech and creator audience",
        include_seo: bool = True,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Generate a structured YouTube script (and optional SEO package) for a topic."""
        state = self._create_state(
            topic,
            goal=f"Generate YouTube script for '{topic}'",
            project_name=project_name,
        )
        steps: list[tuple[str, dict, bool]] = [
            (
                "generate_script",
                {
                    "topic": topic,
                    "duration_minutes": duration_minutes,
                    "tone": tone,
                    "audience": audience,
                },
                True,
            )
        ]
        if include_seo:
            steps.append(("generate_seo_metadata", {"topic": topic}, True))
        return self._run_tool_sequence(state, steps, progress_hook=progress_hook)

    def render_faceless_video(
        self,
        topic_or_url: str,
        variations: int = 2,
        duration_minutes: float = 4.0,
        voice: str | None = None,
        burn_subtitles: bool = True,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Full faceless video pipeline: optional research -> script -> SEO -> visuals -> TTS -> 1080p MP4."""
        state = self._create_state(
            topic_or_url,
            goal=f"Render faceless 1080p MP4 video for '{topic_or_url}'",
            project_name=project_name,
        )
        steps: list[tuple[str, dict, bool]] = []
        if is_youtube_url(topic_or_url):
            steps.extend(
                [
                    ("fetch_video_metadata", {"url": topic_or_url}, True),
                    ("extract_transcript", {"url": topic_or_url}, False),
                    ("analyze_video_content", {}, True),
                ]
            )
        steps.extend(
            [
                ("generate_script", {"duration_minutes": duration_minutes}, True),
                ("generate_seo_metadata", {}, True),
                ("craft_thumbnail_prompts", {"variations": variations}, True),
                ("generate_thumbnail_image", {"apply_text_overlay": True}, False),
                ("generate_voiceover", {"voice": voice} if voice else {}, True),
                ("render_faceless_video", {"burn_subtitles": burn_subtitles}, True),
            ]
        )
        return self._run_tool_sequence(state, steps, progress_hook=progress_hook)

    def create_shorts(
        self,
        url: str,
        max_clips: int = 2,
        burn_subtitles: bool = True,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Repurpose a YouTube URL into AI-selected 9:16 vertical captioned Shorts."""
        state = self._create_state(
            url,
            goal=f"Create {max_clips} vertical YouTube Short(s) from {url}",
            project_name=project_name,
        )
        return self._run_tool_sequence(
            state,
            [
                ("fetch_video_metadata", {"url": url}, True),
                ("extract_transcript", {"url": url}, True),
                ("create_youtube_shorts", {"max_clips": max_clips, "burn_subtitles": burn_subtitles}, True),
            ],
            progress_hook=progress_hook,
        )

    def generate_thumbnails(
        self,
        topic: str,
        variations: int = 2,
        overlay_text: str | None = None,
        style: str | None = None,
        apply_overlay: bool = True,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Design thumbnail concepts and generate real thumbnail image files."""
        state = self._create_state(
            topic,
            goal=f"Generate {variations} YouTube thumbnail(s) for '{topic}'",
            project_name=project_name,
        )
        prompt_args: dict = {"topic": topic, "variations": variations}
        if style:
            prompt_args["style"] = style
        if overlay_text:
            prompt_args["overlay_text"] = overlay_text

        return self._run_tool_sequence(
            state,
            [
                ("craft_thumbnail_prompts", prompt_args, True),
                ("generate_thumbnail_image", {"apply_text_overlay": apply_overlay}, True),
            ],
            progress_hook=progress_hook,
        )

    def process_video(
        self,
        url: str,
        audio_only: bool = False,
        extract_audio: bool = False,
        clip_start: float | None = None,
        clip_duration: float | None = None,
        normalize: bool = False,
        project_name: str | None = None,
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        """Download media via yt-dlp and optionally run FFmpeg audio/clip processing."""
        state = self._create_state(
            url,
            goal=f"Download and process media for {url}",
            project_name=project_name,
        )
        steps: list[tuple[str, dict, bool]] = [
            ("fetch_video_metadata", {"url": url}, False),
            ("download_media", {"url": url, "audio_only": audio_only}, True),
        ]
        if extract_audio and not audio_only:
            steps.append(("process_video_media", {"operation": "extract_audio"}, True))
        if clip_start is not None or clip_duration is not None:
            steps.append(
                (
                    "process_video_media",
                    {
                        "operation": "trim_clip",
                        "start_seconds": clip_start or 0.0,
                        "duration_seconds": clip_duration or 30.0,
                    },
                    True,
                )
            )
        if normalize:
            steps.append(("process_video_media", {"operation": "normalize_audio"}, True))

        return self._run_tool_sequence(state, steps, progress_hook=progress_hook)

    def _run_tool_sequence(
        self,
        state: WorkflowState,
        steps: list[tuple[str, dict, bool]],
        progress_hook: Callable[[str], None] | None = None,
    ) -> WorkflowState:
        state.status = WorkflowStatus.RUNNING
        self._persist(state)
        ctx = self._build_context(state)

        for idx, (tool_name, args, required) in enumerate(steps, start=1):
            state.current_step = idx
            result: ToolResult = self.registry.invoke(
                name=tool_name,
                ctx=ctx,
                arguments=args,
                step=idx,
                progress_hook=progress_hook,
            )
            self._persist(state)
            if not result.success and required:
                state.status = WorkflowStatus.FAILED
                state.final_summary = result.error or result.summary
                self._persist(state)
                raise RuntimeError(state.final_summary)

        state.status = WorkflowStatus.COMPLETED
        state.final_summary = f"Completed: {', '.join(state.steps_completed)}"
        self._persist(state)
        return state
