from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from s_memrl.config import LLMSettings


@dataclass(frozen=True)
class ChatResponse:
    content: str
    model: str
    usage: dict[str, Any]


class OpenAIChatClient:
    """Small OpenAI-compatible chat wrapper that keeps secrets in env vars."""

    def __init__(self, settings: LLMSettings):
        if not settings.api_key:
            raise ValueError(
                f"Missing API key. Set the {settings.api_key_env} environment variable."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the openai package to use OpenAIChatClient") from exc

        self._settings = settings
        self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        model_name = model or self._settings.chat_model
        completion = self._client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=self._settings.temperature if temperature is None else temperature,
            max_tokens=self._settings.max_tokens if max_tokens is None else max_tokens,
        )
        choice = completion.choices[0].message
        usage = completion.usage.model_dump() if completion.usage is not None else {}
        return ChatResponse(content=choice.content or "", model=model_name, usage=usage)

