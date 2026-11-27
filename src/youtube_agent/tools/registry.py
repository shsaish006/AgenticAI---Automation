"""Factory for the default agent tool registry."""

from __future__ import annotations

from youtube_agent.tools.base import ToolRegistry
from youtube_agent.tools.content_tools import (
    AnalyzeVideoContentTool,
    CraftThumbnailPromptsTool,
    GenerateScriptTool,
    GenerateSEOTool,
    GenerateThumbnailImageTool,
)
from youtube_agent.tools.media_production_tools import (
    CreateShortsTool,
    GenerateVoiceoverTool,
    RenderFacelessVideoTool,
)
from youtube_agent.tools.youtube_tools import (
    DownloadMediaTool,
    ExtractTranscriptTool,
    FetchVideoMetadataTool,
    ProcessVideoMediaTool,
)


def build_default_registry() -> ToolRegistry:
    """Register all built-in YouTube automation tools."""
    registry = ToolRegistry()
    for tool in (
        FetchVideoMetadataTool(),
        ExtractTranscriptTool(),
        AnalyzeVideoContentTool(),
        GenerateScriptTool(),
        GenerateSEOTool(),
        CraftThumbnailPromptsTool(),
        GenerateThumbnailImageTool(),
        GenerateVoiceoverTool(),
        RenderFacelessVideoTool(),
        CreateShortsTool(),
        DownloadMediaTool(),
        ProcessVideoMediaTool(),
    ):
        registry.register(tool)
    return registry
