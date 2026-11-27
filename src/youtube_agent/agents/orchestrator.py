"""Autonomous Orchestrator Agent that plans, selects tools, handles failures, and persists state."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from youtube_agent.models.schemas import InputType, WorkflowState, WorkflowStatus, utc_now
from youtube_agent.services.storage import StateStore
from youtube_agent.tools.base import ToolContext, ToolRegistry
from youtube_agent.utils.logging import get_logger

logger = get_logger("agents.orchestrator")


class OrchestratorAgent:
    """LLM-driven ReAct / tool-calling orchestrator for YouTube workflows."""

    SYSTEM_PROMPT = """You are the YouTube Agent Orchestrator.
Your job is to complete the user's YouTube automation goal by choosing the right tools in a logical order, inspecting what has already been completed, and adapting if any tool fails.

Guidelines:
1. If the input is a YouTube URL and metadata hasn't been fetched yet, start with `fetch_video_metadata` and `extract_transcript` (if transcript fails because captions are disabled, continue cleanly with `analyze_video_content` using metadata).
2. For full automation runs:
   - Research/Analyze (`analyze_video_content`)
   - Script (`generate_script`)
   - SEO (`generate_seo_metadata`)
   - Thumbnail concepts (`craft_thumbnail_prompts`)
   - Real thumbnail images (`generate_thumbnail_image`)
   - If faceless video rendering is requested in the goal: `generate_voiceover` then `render_faceless_video`
   - If Shorts creation is requested in the goal: `create_youtube_shorts`
   - Media download/processing (`download_media` / `process_video_media`) ONLY when requested in the goal.
3. Never repeat the exact same failing tool call with identical arguments.
4. If `generate_thumbnail_image` or `render_faceless_video` fails due to missing API credentials or missing FFmpeg, report that clearly in your final summary rather than retrying endlessly.
5. Once the goal is satisfied, respond with plain text summarizing what was produced (no tool call) to finish."""

    def __init__(
        self,
        registry: ToolRegistry,
        state_store: StateStore,
        progress_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.registry = registry
        self.state_store = state_store
        self.progress_hook = progress_hook

    def run(self, state: WorkflowState, ctx: ToolContext) -> WorkflowState:
        """Execute the autonomous tool-calling loop until completion or max_steps."""
        state.status = WorkflowStatus.RUNNING
        state.updated_at = utc_now()
        self._persist(ctx, state)

        tool_schemas = self.registry.get_schemas()
        seen_failures: set[tuple[str, str]] = set()

        try:
            while state.current_step < state.max_steps:
                state.current_step += 1
                context_prompt = self._build_context_prompt(state)

                if self.progress_hook:
                    self.progress_hook(
                        f"Agent planning step {state.current_step}/{state.max_steps}..."
                    )

                decision = ctx.llm.plan_next_action(
                    system_prompt=self.SYSTEM_PROMPT,
                    context_prompt=context_prompt,
                    tool_schemas=tool_schemas,
                )
                logger.info(
                    "Step %d decision: action=%s tool=%s thought=%s",
                    state.current_step,
                    decision.action,
                    decision.tool_name,
                    decision.thought,
                )

                if decision.action == "finish" or not decision.tool_name:
                    state.final_summary = decision.final_response or decision.thought
                    state.status = WorkflowStatus.COMPLETED
                    state.updated_at = utc_now()
                    self._persist(ctx, state)
                    return state

                call_key = (
                    decision.tool_name,
                    json.dumps(decision.arguments, sort_keys=True),
                )
                if call_key in seen_failures:
                    msg = (
                        f"Stopped repeated failing call to '{decision.tool_name}' "
                        f"with identical arguments."
                    )
                    state.errors.append(msg)
                    state.final_summary = (
                        f"Workflow stopped early after encountering a non-recoverable error: {msg}"
                    )
                    state.status = WorkflowStatus.FAILED
                    state.updated_at = utc_now()
                    self._persist(ctx, state)
                    return state

                result = self.registry.invoke(
                    name=decision.tool_name,
                    ctx=ctx,
                    arguments=decision.arguments,
                    step=state.current_step,
                    progress_hook=self.progress_hook,
                )

                if not result.success:
                    seen_failures.add(call_key)

                state.updated_at = utc_now()
                self._persist(ctx, state)

            state.final_summary = (
                f"Reached max_steps ({state.max_steps}). Completed steps: "
                f"{', '.join(state.steps_completed) or 'none'}."
            )
            state.status = WorkflowStatus.COMPLETED
            state.updated_at = utc_now()
            self._persist(ctx, state)
            return state
        except Exception as exc:
            logger.exception("Orchestrator failed on step %d", state.current_step)
            state.errors.append(str(exc))
            state.status = WorkflowStatus.FAILED
            state.final_summary = f"Workflow failed: {exc}"
            state.updated_at = utc_now()
            self._persist(ctx, state)
            raise

    def _persist(self, ctx: ToolContext, state: WorkflowState) -> None:
        ctx.storage.save_workflow_state(state)
        self.state_store.save_state(state)

    @staticmethod
    def _build_context_prompt(state: WorkflowState) -> str:
        produced = {
            "has_metadata": state.metadata is not None,
            "has_transcript": state.transcript is not None,
            "has_analysis": state.analysis is not None,
            "has_script": state.script is not None,
            "has_seo": state.seo is not None,
            "thumbnail_concepts_count": len(state.thumbnail_concepts),
            "generated_thumbnails_count": len(state.thumbnails),
            "has_voiceover": state.voiceover is not None,
            "short_clips_count": len(state.short_clips),
            "media_artifacts_count": len(state.media_artifacts),
        }
        recent_history: list[dict[str, Any]] = [
            {
                "step": r.step,
                "tool": r.tool_name,
                "success": r.success,
                "summary": r.output_summary,
                "error": r.error,
            }
            for r in state.history[-8:]
        ]
        input_label = "YouTube URL" if state.input_type == InputType.URL else "Topic"
        return (
            f"Goal: {state.goal}\n"
            f"Input ({input_label}): {state.input_value}\n"
            f"Project Directory: {state.project_dir}\n"
            f"Current Artifacts State: {json.dumps(produced)}\n"
            f"Recent Execution History: {json.dumps(recent_history)}\n\n"
            "Decide the single next tool call needed to advance the goal, or finish if all "
            "requested outputs have been produced."
        )
