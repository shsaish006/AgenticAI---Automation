"""LLM service supporting Google Gemini and OpenAI-compatible APIs via httpx."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from youtube_agent.utils.config import Settings
from youtube_agent.utils.logging import get_logger
from youtube_agent.utils.text import extract_json_object

logger = get_logger("services.llm")

TModel = TypeVar("TModel", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """Raised when required LLM credentials are missing."""


class LLMRequestError(RuntimeError):
    """Raised when an LLM API request fails or returns invalid data."""


@dataclass
class AgentDecision:
    """Structured decision returned by the LLM during an agentic planning step."""

    thought: str
    action: str  # "tool_call" or "finish"
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    final_response: str = ""


class LLMService:
    """Unified LLM client for structured JSON generation and agent tool-calling."""

    GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    )

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=180.0)
        self._active_gemini_model: str = settings.gemini_model

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _ensure_credentials(self) -> None:
        if self.settings.llm_provider == "gemini" and not self.settings.gemini_api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Add it to your .env file or environment, "
                "or set LLM_PROVIDER=openai with OPENAI_API_KEY."
            )
        if self.settings.llm_provider == "openai" and not self.settings.openai_api_key:
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set. Add it to your .env file or environment, "
                "or set LLM_PROVIDER=gemini with GEMINI_API_KEY."
            )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> str:
        """Call the configured LLM provider and return raw text."""
        self._ensure_credentials()
        if self.settings.llm_provider == "gemini":
            return self._call_gemini_text(system_prompt, user_prompt, temperature, json_mode)
        return self._call_openai_text(system_prompt, user_prompt, temperature, json_mode)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[TModel],
        temperature: float = 0.3,
    ) -> TModel:
        """Generate a response and validate it against a Pydantic model."""
        schema_json = json.dumps(schema_model.model_json_schema(), indent=2)
        augmented_system = (
            f"{system_prompt}\n\n"
            "You MUST respond with ONLY a valid JSON object matching this JSON Schema:\n"
            f"{schema_json}"
        )

        last_error: Exception | None = None
        for attempt in range(2):
            prompt = user_prompt
            if attempt > 0 and last_error is not None:
                prompt = (
                    f"{user_prompt}\n\n"
                    f"Previous output failed JSON/schema validation ({last_error}). "
                    "Return ONLY a strictly valid JSON object matching the schema."
                )
            raw = self.generate_text(
                system_prompt=augmented_system,
                user_prompt=prompt,
                temperature=temperature,
                json_mode=True,
            )
            try:
                parsed = extract_json_object(raw)
                return schema_model.model_validate(parsed)
            except (ValueError, KeyError, TypeError) as exc:
                last_error = exc
                logger.warning("Structured output validation retry (%d/2): %s", attempt + 1, exc)

        raise LLMRequestError(f"Model failed to return valid {schema_model.__name__}: {last_error}")

    def plan_next_action(
        self,
        system_prompt: str,
        context_prompt: str,
        tool_schemas: list[dict[str, Any]],
    ) -> AgentDecision:
        """Ask the LLM to choose the next tool call or finish the workflow."""
        self._ensure_credentials()
        if self.settings.llm_provider == "openai":
            return self._plan_openai_tools(system_prompt, context_prompt, tool_schemas)
        return self._plan_gemini_tools(system_prompt, context_prompt, tool_schemas)

    def _gemini_candidate_models(self) -> list[str]:
        candidates = [self._active_gemini_model, *self.GEMINI_FALLBACK_MODELS]
        seen: set[str] = set()
        ordered: list[str] = []
        for model in candidates:
            if model and model not in seen:
                seen.add(model)
                ordered.append(model)
        return ordered

    def _call_gemini_with_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: LLMRequestError | None = None
        for model in self._gemini_candidate_models():
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
                f"?key={self.settings.gemini_api_key}"
            )
            try:
                data = self._post_json(url, payload, headers={"Content-Type": "application/json"})
                if model != self._active_gemini_model:
                    logger.info("Switched active Gemini model to %s", model)
                    self._active_gemini_model = model
                return data
            except LLMRequestError as exc:
                last_error = exc
                msg = str(exc)
                if any(code in msg for code in (" 429:", " 404:", " 503:")):
                    logger.warning("Gemini model '%s' unavailable (%s); trying fallback...", model, msg[:120])
                    continue
                raise
        assert last_error is not None
        raise last_error

    def _call_gemini_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        gen_config: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        data = self._call_gemini_with_fallback(payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMRequestError(f"Gemini returned no candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
        if not text:
            raise LLMRequestError("Gemini returned empty text response.")
        return text

    def _call_openai_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> str:
        base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.settings.openai_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        data = self._post_json(url, payload, headers=headers)
        choices = data.get("choices") or []
        if not choices:
            raise LLMRequestError(f"OpenAI returned no choices: {data}")
        content = choices[0].get("message", {}).get("content") or ""
        if not content.strip():
            raise LLMRequestError("OpenAI returned empty content.")
        return content.strip()

    def _plan_gemini_tools(
        self,
        system_prompt: str,
        context_prompt: str,
        tool_schemas: list[dict[str, Any]],
    ) -> AgentDecision:
        function_declarations = [
            {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            }
            for t in tool_schemas
        ]
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": context_prompt}]}],
            "tools": [{"functionDeclarations": function_declarations}],
            "generationConfig": {"temperature": 0.2},
        }
        data = self._call_gemini_with_fallback(payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMRequestError(f"Gemini planner returned no candidates: {data}")

        parts = candidates[0].get("content", {}).get("parts") or []
        thoughts: list[str] = []
        for part in parts:
            if "text" in part:
                thoughts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                return AgentDecision(
                    thought=" ".join(thoughts).strip() or f"Calling tool {fc.get('name')}",
                    action="tool_call",
                    tool_name=fc.get("name"),
                    arguments=dict(fc.get("args") or {}),
                )

        text_reply = "\n".join(thoughts).strip()
        return AgentDecision(
            thought=text_reply or "Goal achieved.",
            action="finish",
            final_response=text_reply,
        )

    def _plan_openai_tools(
        self,
        system_prompt: str,
        context_prompt: str,
        tool_schemas: list[dict[str, Any]],
    ) -> AgentDecision:
        base_url = (self.settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tool_schemas
        ]
        payload: dict[str, Any] = {
            "model": self.settings.openai_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context_prompt},
            ],
            "tools": tools,
            "tool_choice": "auto",
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        data = self._post_json(url, payload, headers=headers)
        choices = data.get("choices") or []
        if not choices:
            raise LLMRequestError(f"OpenAI planner returned no choices: {data}")
        message = choices[0].get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            first = tool_calls[0]
            fn = first.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            return AgentDecision(
                thought=(message.get("content") or f"Calling {fn.get('name')}").strip(),
                action="tool_call",
                tool_name=fn.get("name"),
                arguments=args,
            )

        content = (message.get("content") or "Goal achieved.").strip()
        return AgentDecision(
            thought=content,
            action="finish",
            final_response=content,
        )

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        max_retries: int = 3,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                response = self._client.post(url, json=payload, headers=headers)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < max_retries - 1:
                    if self._owns_client:
                        time.sleep(2.0 * (attempt + 1))
                    continue
                if response.status_code >= 400:
                    raise LLMRequestError(
                        f"LLM API error {response.status_code}: {response.text[:500]}"
                    )
                return response.json()
            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning("LLM request timed out (attempt %d/%d): %s", attempt + 1, max_retries, exc)
                if attempt < max_retries - 1 and self._owns_client:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise LLMRequestError(f"HTTP timeout communicating with LLM provider: {exc}") from exc
            except httpx.HTTPError as exc:
                raise LLMRequestError(f"HTTP error communicating with LLM provider: {exc}") from exc
        raise LLMRequestError(f"LLM request failed after {max_retries} attempts: {last_exc}")
