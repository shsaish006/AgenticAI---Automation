"""Text-to-speech narration and timed SRT subtitle generation service."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from youtube_agent.models.schemas import VideoScript, VoiceoverArtifact
from youtube_agent.utils.config import Settings
from youtube_agent.utils.logging import get_logger

logger = get_logger("services.tts")


class TTSServiceError(RuntimeError):
    """Raised when text-to-speech synthesis fails."""


class TTSService:
    """Synthesizes spoken narration audio and synced SRT captions from a VideoScript."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=120.0)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    @staticmethod
    def build_narration_text(script: VideoScript) -> str:
        """Assemble clean spoken narration text from a structured VideoScript."""
        parts = [script.hook.strip(), script.intro.strip()]
        for section in script.sections:
            if section.narration.strip():
                parts.append(section.narration.strip())
        if script.outro_cta.strip():
            parts.append(script.outro_cta.strip())
        return "\n\n".join(p for p in parts if p)

    def synthesize_script(
        self,
        script: VideoScript,
        media_dir: Path,
        voice: str | None = None,
    ) -> VoiceoverArtifact:
        """Generate narration MP3 (and SRT subtitles when supported) in `media_dir`."""
        media_dir.mkdir(parents=True, exist_ok=True)
        narration_text = self.build_narration_text(script)
        if not narration_text:
            raise TTSServiceError("Script contains no narration text to synthesize.")

        audio_path = media_dir / "voiceover.mp3"
        srt_path = media_dir / "captions.srt"

        if self.settings.tts_provider == "openai":
            selected_voice = voice or self.settings.openai_tts_voice
            self._synthesize_openai(narration_text, audio_path, selected_voice)
            return VoiceoverArtifact(
                script_title=script.working_title,
                provider="openai",
                voice=selected_voice,
                audio_path=str(audio_path),
                subtitle_path=None,
            )

        selected_voice = voice or self.settings.tts_voice
        has_subs = asyncio.run(
            self._synthesize_edge_async(narration_text, selected_voice, audio_path, srt_path)
        )
        return VoiceoverArtifact(
            script_title=script.working_title,
            provider="edge",
            voice=selected_voice,
            audio_path=str(audio_path),
            subtitle_path=str(srt_path) if has_subs and srt_path.exists() else None,
        )

    async def _synthesize_edge_async(
        self,
        text: str,
        voice: str,
        audio_path: Path,
        srt_path: Path,
    ) -> bool:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSServiceError(
                "edge-tts is not installed. Run `pip install edge-tts`."
            ) from exc

        communicate = edge_tts.Communicate(text, voice)
        submaker = edge_tts.SubMaker()
        audio_bytes = bytearray()

        try:
            async for chunk in communicate.stream():
                chunk_type = chunk.get("type")
                if chunk_type == "audio" and chunk.get("data"):
                    audio_bytes.extend(chunk["data"])
                elif chunk_type in {"WordBoundary", "SentenceBoundary"}:
                    submaker.feed(chunk)
        except Exception as exc:
            raise TTSServiceError(f"Edge TTS synthesis failed: {exc}") from exc

        if not audio_bytes:
            raise TTSServiceError("Edge TTS returned empty audio stream.")

        audio_path.write_bytes(bytes(audio_bytes))

        srt_text = ""
        if hasattr(submaker, "get_srt"):
            srt_text = submaker.get_srt()
        elif hasattr(submaker, "generate_subs"):
            srt_text = submaker.generate_subs()

        if srt_text and srt_text.strip():
            srt_path.write_text(srt_text, encoding="utf-8")
            return True
        return False

    def _synthesize_openai(self, text: str, audio_path: Path, voice: str) -> None:
        if not self.settings.openai_api_key:
            raise TTSServiceError(
                "OPENAI_API_KEY is required when TTS_PROVIDER=openai. "
                "Set OPENAI_API_KEY in .env or switch TTS_PROVIDER=edge."
            )
        base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/audio/speech"
        payload = {
            "model": self.settings.openai_tts_model,
            "input": text[:4096],
            "voice": voice,
            "response_format": "mp3",
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = self._client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise TTSServiceError(
                    f"OpenAI TTS error {resp.status_code}: {resp.text[:400]}"
                )
            audio_path.write_bytes(resp.content)
        except httpx.HTTPError as exc:
            raise TTSServiceError(f"OpenAI TTS HTTP error: {exc}") from exc
