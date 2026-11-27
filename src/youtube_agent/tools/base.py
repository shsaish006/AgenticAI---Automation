"""Base abstractions for agent tools and the shared execution context."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from youtube_agent.models.schemas import ToolCallRecord, WorkflowState
from youtube_agent.services.ffmpeg_service import FFmpegService
from youtube_agent.services.image_service import ImageGenerationService
from youtube_agent.services.llm_service import LLMService
from youtube_agent.services.storage import ProjectStorage
from youtube_agent.services.tts_service import TTSService
from youtube_agent.services.youtube_service import YouTubeService
from youtube_agent.utils.config import Settings
from youtube_agent.utils.logging import get_logger

logger = get_logger("tools")


@dataclass
class ToolContext:
    """Runtime services and mutable workflow state passed into every tool."""

    settings: Settings
    state: WorkflowState
    storage: ProjectStorage
    youtube: YouTubeService
    llm: LLMService
    image: ImageGenerationService
    ffmpeg: FFmpegService
    tts: TTSService


class ToolResult(BaseModel):
    """Normalized outcome returned by every tool execution."""

    success: bool
    summary: str
    data: dict[str, Any] = {}
    error: str | None = None


class BaseTool(ABC):
    """Abstract tool interface exposed to the orchestrator agent."""

    name: str
    description: str

    @abstractmethod
    def parameters_schema(self) -> dict[str, Any]:
        """Return JSON Schema for this tool's input arguments."""

    @abstractmethod
    def execute(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        """Run the tool and return a structured ToolResult."""

    def to_schema(self) -> dict[str, Any]:
        """Return provider-neutral function declaration dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters_schema(),
        }


@dataclass
class ToolRegistry:
    """Registry that stores tools and executes them with timing & audit logging."""

    _tools: dict[str, BaseTool] = field(default_factory=dict)

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def invoke(
        self,
        name: str,
        ctx: ToolContext,
        arguments: dict[str, Any] | None = None,
        step: int = 0,
        progress_hook: Callable[[str], None] | None = None,
    ) -> ToolResult:
        tool = self._tools.get(name)
        args = arguments or {}
        started = time.perf_counter()

        if tool is None:
            result = ToolResult(
                success=False,
                summary=f"Unknown tool '{name}'.",
                error=f"Tool '{name}' is not registered. Available: {', '.join(self.list_names())}",
            )
        else:
            if progress_hook:
                progress_hook(f"Running {name}...")
            try:
                result = tool.execute(ctx, **args)
            except Exception as exc:
                logger.exception("Tool %s raised an unexpected error", name)
                result = ToolResult(
                    success=False,
                    summary=f"Tool '{name}' failed: {exc}",
                    error=str(exc),
                )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        record = ToolCallRecord(
            step=step,
            tool_name=name,
            arguments=args,
            success=result.success,
            output_summary=result.summary,
            error=result.error,
            duration_ms=elapsed_ms,
        )
        ctx.state.history.append(record)
        if result.success and name not in ctx.state.steps_completed:
            ctx.state.steps_completed.append(name)
        if not result.success and result.error:
            ctx.state.errors.append(f"[{name}] {result.error}")

        return result
