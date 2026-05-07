from __future__ import annotations

from typing import Protocol

from s_memrl.llm.openai_client import ChatResponse

from .parser import CriticParseResult, parse_critic_response
from .prompts import CRITIC_SYSTEM_PROMPT, build_critic_user_prompt


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        ...


class LLMMCACritic:
    """LLM-MCA critic runner with parse retries and neutral fallback."""

    def __init__(
        self,
        chat_client: ChatClient,
        *,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_retries: int = 2,
    ):
        self.chat_client = chat_client
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def evaluate(self, payload: dict, expected_agent_ids: list[str]) -> CriticParseResult:
        messages = [
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": build_critic_user_prompt(payload)},
        ]
        warnings: list[str] = []
        attempts = self.max_retries + 1
        for attempt in range(1, attempts + 1):
            response = self.chat_client.chat(
                messages,
                model=self.model,
                temperature=self.temperature,
            )
            try:
                parsed = parse_critic_response(response.content, expected_agent_ids)
                if warnings:
                    return CriticParseResult(
                        agents=parsed.agents,
                        warnings=[*warnings, *parsed.warnings],
                    )
                return parsed
            except ValueError as exc:
                warnings.append(f"Critic parse attempt {attempt} failed: {exc}")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was invalid. Return only a valid JSON "
                            "object following the required schema."
                        ),
                    }
                )

        fallback_text = '{"agents": {}}'
        fallback = parse_critic_response(fallback_text, expected_agent_ids)
        return CriticParseResult(agents=fallback.agents, warnings=[*warnings, *fallback.warnings])

