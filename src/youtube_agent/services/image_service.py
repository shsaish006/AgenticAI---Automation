"""Real AI image generation service and Pillow YouTube thumbnail compositor."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from youtube_agent.models.schemas import GeneratedThumbnail, ThumbnailConcept
from youtube_agent.utils.config import Settings
from youtube_agent.utils.logging import get_logger

logger = get_logger("services.image")


class ImageConfigurationError(RuntimeError):
    """Raised when image-generation API credentials are missing."""


class ImageGenerationError(RuntimeError):
    """Raised when an image-generation API request fails."""


class ThumbnailCompositor:
    """Formats generated artwork to 1280x720 and applies optional high-contrast YouTube text."""

    TARGET_SIZE = (1280, 720)

    def process_thumbnail(
        self,
        raw_path: Path,
        output_path: Path,
        overlay_text: str | None = None,
    ) -> tuple[int, int]:
        """Resize/crop to 1280x720 and optionally render crisp bold overlay text."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(raw_path) as img:
            rgb = img.convert("RGBA")
            fitted = self._fit_cover(rgb, self.TARGET_SIZE)
            if overlay_text and overlay_text.strip():
                fitted = self._draw_youtube_overlay(fitted, overlay_text.strip())
            fitted.convert("RGB").save(output_path, format="PNG", optimize=True)
        return self.TARGET_SIZE

    @staticmethod
    def _fit_cover(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
        target_w, target_h = target_size
        src_w, src_h = image.size
        if (src_w, src_h) == target_size:
            return image.copy()

        scale = max(target_w / src_w, target_h / src_h)
        new_w = round(src_w * scale)
        new_h = round(src_h * scale)
        resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        font_candidates = [
            "C:/Windows/Fonts/impact.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for candidate in font_candidates:
            if Path(candidate).exists():
                try:
                    return ImageFont.truetype(candidate, size=size)
                except OSError:
                    continue
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()

    def _draw_youtube_overlay(self, base: Image.Image, text: str) -> Image.Image:
        width, height = base.size
        canvas = base.copy()

        # Add subtle bottom dark gradient scrim for readability
        scrim = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        scrim_draw = ImageDraw.Draw(scrim)
        gradient_top = int(height * 0.45)
        for y in range(gradient_top, height):
            alpha = int(175 * ((y - gradient_top) / max(1, height - gradient_top)))
            scrim_draw.line([(0, y), (width, y)], fill=(0, 0, 0, alpha))
        canvas = Image.alpha_composite(canvas, scrim)

        # Wrap text to <= 3 lines of punchy uppercase words
        words = text.upper().split()
        lines: list[str] = []
        current: list[str] = []
        for word in words:
            current.append(word)
            if len(" ".join(current)) > 16 and len(current) > 1:
                current.pop()
                lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))
        lines = lines[:3]

        font_size = 96 if len(lines) <= 2 else 78
        font = self._load_font(font_size)

        # Draw shadow layer first
        shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_layer)

        line_heights: list[int] = []
        line_widths: list[int] = []
        for line in lines:
            bbox = shadow_draw.textbbox((0, 0), line, font=font, stroke_width=6)
            line_widths.append(bbox[2] - bbox[0])
            line_heights.append(bbox[3] - bbox[1])

        line_spacing = 14
        total_h = sum(line_heights) + line_spacing * max(0, len(lines) - 1)
        y_cursor = height - total_h - 46

        for idx, line in enumerate(lines):
            x = max(48, (width - line_widths[idx]) // 2)
            shadow_draw.text(
                (x + 6, y_cursor + 6),
                line,
                font=font,
                fill=(0, 0, 0, 210),
            )
            y_cursor += line_heights[idx] + line_spacing

        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
        canvas = Image.alpha_composite(canvas, shadow_layer)

        # Draw crisp stroked foreground text (accent yellow on last line, white otherwise)
        text_draw = ImageDraw.Draw(canvas)
        y_cursor = height - total_h - 46
        for idx, line in enumerate(lines):
            x = max(48, (width - line_widths[idx]) // 2)
            fill_color = (255, 221, 51, 255) if (len(lines) > 1 and idx == len(lines) - 1) else (255, 255, 255, 255)
            text_draw.text(
                (x, y_cursor),
                line,
                font=font,
                fill=fill_color,
                stroke_width=7,
                stroke_fill=(12, 12, 14, 255),
            )
            y_cursor += line_heights[idx] + line_spacing

        return canvas

    def create_slide_card(
        self,
        output_path: Path,
        heading: str,
        subtext: str = "",
        badge: str = "YOUTUBE AUTOMATION",
        size: tuple[int, int] = (1920, 1080),
    ) -> Path:
        """Render a clean 1080p slide card for video scenes when external image APIs are unavailable."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        img = Image.new("RGBA", (w, h), (13, 17, 23, 255))
        draw = ImageDraw.Draw(img)

        # Subtle dark tech background grid / glow
        for y in range(0, h, 80):
            draw.line([(0, y), (w, y)], fill=(22, 27, 34, 255), width=1)
        for x in range(0, w, 80):
            draw.line([(x, 0), (x, h)], fill=(22, 27, 34, 255), width=1)

        # Accent top bar
        draw.rectangle([(0, 0), (w, 8)], fill=(37, 99, 235, 255))

        # Badge
        badge_font = self._load_font(28)
        badge_text = badge.upper()
        draw.rounded_rectangle([(120, 140), (120 + len(badge_text) * 18 + 40, 196)], radius=8, fill=(30, 41, 59, 255), outline=(59, 130, 246, 255), width=2)
        draw.text((140, 152), badge_text, font=badge_font, fill=(96, 165, 250, 255))

        # Main heading
        heading_font = self._load_font(72)
        heading_lines = []
        words = heading.split()
        curr: list[str] = []
        for word in words:
            curr.append(word)
            if len(" ".join(curr)) > 30:
                curr.pop()
                heading_lines.append(" ".join(curr))
                curr = [word]
        if curr:
            heading_lines.append(" ".join(curr))
        heading_lines = heading_lines[:4]

        y_pos = 260
        for line in heading_lines:
            draw.text((120, y_pos), line, font=heading_font, fill=(255, 255, 255, 255))
            y_pos += 88

        # Subtext / visual cue
        if subtext:
            sub_font = self._load_font(36)
            draw.text((120, min(y_pos + 40, h - 200)), subtext[:120], font=sub_font, fill=(148, 163, 184, 255))

        img.convert("RGB").save(output_path, format="PNG")
        return output_path


class ImageGenerationService:
    """Real image generation via Google Imagen / Gemini Image or OpenAI Images API."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        compositor: ThumbnailCompositor | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=180.0)
        self.compositor = compositor or ThumbnailCompositor()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _ensure_credentials(self) -> None:
        if self.settings.image_provider in ("gemini", "imagen") and not self.settings.gemini_api_key:
            raise ImageConfigurationError(
                "GEMINI_API_KEY is required for Gemini/Imagen thumbnail generation. "
                "Set GEMINI_API_KEY in .env or switch IMAGE_PROVIDER=openai with OPENAI_API_KEY."
            )
        if self.settings.image_provider == "openai" and not self.settings.openai_api_key:
            raise ImageConfigurationError(
                "OPENAI_API_KEY is required for OpenAI thumbnail generation. "
                "Set OPENAI_API_KEY in .env or switch IMAGE_PROVIDER=gemini with GEMINI_API_KEY."
            )

    def generate_thumbnail(
        self,
        concept: ThumbnailConcept,
        thumbnails_dir: Path,
        apply_text_overlay: bool = True,
    ) -> GeneratedThumbnail:
        """Generate a real image from `concept.image_prompt`, save raw & final 1280x720 PNG."""
        self._ensure_credentials()
        thumbnails_dir.mkdir(parents=True, exist_ok=True)

        idx = concept.variation_index
        raw_path = thumbnails_dir / f"thumbnail_v{idx}_raw.png"
        final_path = thumbnails_dir / f"thumbnail_v{idx}.png"

        full_prompt = (
            f"{concept.image_prompt}. "
            f"16:9 widescreen YouTube thumbnail composition, dramatic studio lighting, "
            f"ultra crisp, high contrast, vivid colors, no watermarks."
        )
        if apply_text_overlay and concept.overlay_text:
            full_prompt += " Leave clean negative space near the bottom for bold headline text."

        provider = self.settings.image_provider
        if provider in ("gemini", "imagen"):
            model = self.settings.gemini_image_model
            image_bytes = self._generate_with_google(model=model, prompt=full_prompt)
        else:
            model = self.settings.openai_image_model
            image_bytes = self._generate_with_openai(model=model, prompt=full_prompt)

        raw_path.write_bytes(image_bytes)
        overlay = concept.overlay_text if apply_text_overlay else None
        width, height = self.compositor.process_thumbnail(raw_path, final_path, overlay_text=overlay)

        return GeneratedThumbnail(
            variation_index=idx,
            concept_name=concept.concept_name,
            provider=provider,
            model=model,
            prompt_used=full_prompt,
            overlay_text=overlay or "",
            raw_image_path=str(raw_path),
            final_image_path=str(final_path),
            width=width,
            height=height,
        )

    def _generate_with_google(self, model: str, prompt: str) -> bytes:
        if model.startswith("imagen"):
            return self._call_imagen_predict(model, prompt)
        return self._call_gemini_native_image(model, prompt)

    def _call_imagen_predict(self, model: str, prompt: str) -> bytes:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:predict"
            f"?key={self.settings.gemini_api_key}"
        )
        payload = {
            "instances": [{"prompt": prompt}],
            "parameters": {
                "sampleCount": 1,
                "aspectRatio": "16:9",
            },
        }
        try:
            resp = self._client.post(
                url, json=payload, headers={"Content-Type": "application/json"}
            )
            if resp.status_code >= 400:
                raise ImageGenerationError(
                    f"Imagen API error {resp.status_code}: {resp.text[:500]}"
                )
            data = resp.json()
        except httpx.HTTPError as exc:
            raise ImageGenerationError(f"Imagen HTTP error: {exc}") from exc

        predictions = data.get("predictions") or []
        if not predictions or "bytesBase64Encoded" not in predictions[0]:
            raise ImageGenerationError(f"Imagen returned unexpected payload: {data}")
        return base64.b64decode(predictions[0]["bytesBase64Encoded"])

    def _call_gemini_native_image(self, model: str, prompt: str) -> bytes:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={self.settings.gemini_api_key}"
        )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }
        try:
            resp = self._client.post(
                url, json=payload, headers={"Content-Type": "application/json"}
            )
            if resp.status_code >= 400:
                raise ImageGenerationError(
                    f"Gemini Image API error {resp.status_code}: {resp.text[:500]}"
                )
            data = resp.json()
        except httpx.HTTPError as exc:
            raise ImageGenerationError(f"Gemini Image HTTP error: {exc}") from exc

        candidates = data.get("candidates") or []
        for candidate in candidates:
            for part in candidate.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    return base64.b64decode(inline["data"])

        raise ImageGenerationError(f"Gemini did not return image bytes: {data}")

    def _generate_with_openai(self, model: str, prompt: str) -> bytes:
        base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/images/generations"
        size = "1536x1024" if model.startswith("gpt-image") else "1792x1024"
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
        }
        if model.startswith("dall-e"):
            payload["response_format"] = "b64_json"

        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = self._client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise ImageGenerationError(
                    f"OpenAI Image API error {resp.status_code}: {resp.text[:500]}"
                )
            data = resp.json()
        except httpx.HTTPError as exc:
            raise ImageGenerationError(f"OpenAI Image HTTP error: {exc}") from exc

        items = data.get("data") or []
        if not items:
            raise ImageGenerationError(f"OpenAI Image API returned no data: {data}")
        first = items[0]
        if first.get("b64_json"):
            return base64.b64decode(first["b64_json"])
        if first.get("url"):
            img_resp = self._client.get(first["url"])
            img_resp.raise_for_status()
            return img_resp.content
        raise ImageGenerationError(f"OpenAI Image payload missing image data: {first}")
