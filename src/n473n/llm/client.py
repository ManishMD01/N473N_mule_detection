"""LLM client with a deterministic mock/fallback path."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from openai import OpenAI

from ..config import Settings


class LLMError(RuntimeError):
    """Raised when the LLM provider cannot produce a usable response."""


class MockLLMClient:
    """Client that always raises so the investigator uses its mock report."""

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise LLMError("LLM client is in mock/fallback mode")


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat client with JSON-object output."""

    def __init__(self, settings: Settings) -> None:
        api_key = os.getenv(settings.llm.api_key_env)
        if not api_key:
            raise LLMError(f"Missing API key environment variable: {settings.llm.api_key_env}")
        self.settings = settings
        self._client = OpenAI(
            api_key=api_key,
            base_url=settings.llm.base_url,
            timeout=settings.llm.timeout_seconds,
        )

    def generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.settings.llm.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.settings.llm.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    temperature=self.settings.llm.temperature,
                    max_tokens=self.settings.llm.max_tokens,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content or ""
                return json.loads(content)
            except Exception as exc:  # noqa: BLE001 - fall back to mock at a higher level
                last_error = exc
                if attempt < self.settings.llm.max_retries:
                    time.sleep(0.4 * (attempt + 1))
        raise LLMError(f"LLM request failed: {last_error}") from last_error


def create_llm_client(settings: Settings) -> OpenAICompatibleClient | MockLLMClient:
    if settings.llm.provider == "mock":
        return MockLLMClient()
    if not os.getenv(settings.llm.api_key_env):
        return MockLLMClient()
    return OpenAICompatibleClient(settings)
