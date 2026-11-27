"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for YouTube Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM configuration
    llm_provider: Literal["gemini", "openai"] = Field(
        default="gemini",
        description="Primary LLM provider used for planning, analysis, and generation.",
    )
    gemini_api_key: str | None = Field(default=None, description="Google Gemini API key.")
    gemini_model: str = Field(default="gemini-3.8-flash", description="Gemini model ID.")

    openai_api_key: str | None = Field(default=None, description="OpenAI API key.")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI chat model ID.")
    openai_base_url: str | None = Field(
        default=None,
        description="Optional OpenAI-compatible base URL.",
    )

    # Image generation configuration
    image_provider: Literal["gemini", "imagen", "openai"] = Field(
        default="gemini",
        description="Image generation provider for thumbnails.",
    )
    gemini_image_model: str = Field(
        default="gemini-3.1-flash-image",
        description="Gemini/Imagen model ID for image generation.",
    )
    openai_image_model: str = Field(
        default="gpt-image-1",
        description="OpenAI image model ID (e.g., gpt-image-1 or dall-e-3).",
    )

    # Voiceover / TTS configuration
    tts_provider: Literal["edge", "openai"] = Field(
        default="edge",
        description="Text-to-speech provider for automated voiceovers.",
    )
    tts_voice: str = Field(
        default="en-US-AndrewMultilingualNeural",
        description="Edge TTS neural voice name.",
    )
    openai_tts_model: str = Field(default="tts-1", description="OpenAI TTS model.")
    openai_tts_voice: str = Field(default="onyx", description="OpenAI TTS voice.")

    # Channel profile
    default_channel_niche: str = Field(
        default="Tech, AI & Developer Education",
        description="Default niche context for scripts, thumbnails, and metadata.",
    )

    # Storage & runtime
    output_dir: Path = Field(default=Path("outputs"), description="Directory for project outputs.")
    assets_dir: Path = Field(default=Path("assets"), description="Directory for static assets.")
    database_path: Path = Field(
        default=Path("outputs/youtube_agent.db"),
        description="SQLite database path for workflow state tracking.",
    )
    log_level: str = Field(default="INFO", description="Logging verbosity.")
    max_agent_steps: int = Field(default=15, ge=1, le=50, description="Max orchestrator steps.")

    # Media binaries
    ffmpeg_path: str | None = Field(default=None, description="Optional path to ffmpeg binary.")
    ffprobe_path: str | None = Field(default=None, description="Optional path to ffprobe binary.")

    @staticmethod
    def _resolve_media_binary(explicit: str | None, binary_name: str) -> str | None:
        if explicit:
            candidate = Path(explicit)
            return str(candidate) if candidate.exists() else shutil.which(explicit)
        on_path = shutil.which(binary_name)
        if on_path:
            return on_path

        # Check Windows registry persistent User and Machine PATH (in case terminal hasn't reloaded)
        if hasattr(os, "environ"):
            candidate_dirs: list[Path] = []
            for scope in ("User", "Machine"):
                try:
                    import subprocess
                    out = subprocess.run(
                        ["powershell", "-NoProfile", "-Command", f"[System.Environment]::GetEnvironmentVariable('Path', '{scope}')"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    for p in out.stdout.strip().split(";"):
                        if p.strip():
                            candidate_dirs.append(Path(p.strip()))
                except Exception:
                    pass

            for folder in candidate_dirs:
                target = folder / f"{binary_name}.exe"
                if target.exists():
                    return str(target)

        # Fallback: search WinGet Packages directory
        winget_pkgs = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            matches = list(winget_pkgs.glob(f"**/{binary_name}.exe"))
            if matches:
                return str(matches[0])

        # Fallback: WinGet symlinks directory
        winget_link = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / f"{binary_name}.exe"
        if winget_link.exists():
            return str(winget_link)
        return None

    def resolve_ffmpeg(self) -> str | None:
        """Return configured, PATH-discovered, or WinGet-installed ffmpeg executable path."""
        return self._resolve_media_binary(self.ffmpeg_path, "ffmpeg")

    def resolve_ffprobe(self) -> str | None:
        """Return configured, PATH-discovered, or WinGet-installed ffprobe executable path."""
        return self._resolve_media_binary(self.ffprobe_path, "ffprobe")

    def has_llm_credentials(self) -> bool:
        """Check whether credentials exist for the active LLM provider."""
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key and self.gemini_api_key.strip())
        return bool(self.openai_api_key and self.openai_api_key.strip())

    def has_image_credentials(self) -> bool:
        """Check whether credentials exist for the active image provider."""
        if self.image_provider in ("gemini", "imagen"):
            return bool(self.gemini_api_key and self.gemini_api_key.strip())
        return bool(self.openai_api_key and self.openai_api_key.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear settings cache and reload from environment/`.env`."""
    get_settings.cache_clear()
    return get_settings()
