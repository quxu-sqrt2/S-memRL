from __future__ import annotations

from dataclasses import dataclass

from s_memrl.credit import LLMMCACritic
from s_memrl.llm.openai_client import ChatResponse


@dataclass
class FakeChatClient:
    responses: list[str]

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):  # noqa: ANN001
        return ChatResponse(content=self.responses.pop(0), model=model or "fake", usage={})


def test_critic_runner_parses_first_valid_response():
    client = FakeChatClient(
        responses=[
            '{"agents": {"planner": {"r_social": 0.5, "subscores": {}, "rationale": "ok"}}}'
        ]
    )
    critic = LLMMCACritic(client)

    result = critic.evaluate({"task_id": "T001"}, ["planner"])

    assert result.agents["planner"].r_social == 0.5


def test_critic_runner_retries_then_parses():
    client = FakeChatClient(
        responses=[
            "not json",
            '{"agents": {"planner": {"r_social": 0.25, "subscores": {}, "rationale": "ok"}}}',
        ]
    )
    critic = LLMMCACritic(client, max_retries=1)

    result = critic.evaluate({"task_id": "T001"}, ["planner"])

    assert result.agents["planner"].r_social == 0.25
    assert result.warnings[0].startswith("Critic parse attempt 1 failed")


def test_critic_runner_falls_back_after_retries():
    client = FakeChatClient(responses=["bad", "still bad"])
    critic = LLMMCACritic(client, max_retries=1)

    result = critic.evaluate({"task_id": "T001"}, ["planner"])

    assert result.agents["planner"].missing
    assert any("Missing critic score for agent: planner" in warning for warning in result.warnings)

