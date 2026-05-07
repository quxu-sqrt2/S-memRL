from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AgentStep:
    task_id: str
    episode_id: str
    turn_id: int
    agent_id: str
    role: str
    input_context: str
    retrieved_memory_ids: list[str]
    output_text: str
    token_in: int | None = None
    token_out: int | None = None
    verifier_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeTrajectory:
    task_id: str
    episode_id: str
    steps: list[AgentStep] = field(default_factory=list)

    def append(self, step: AgentStep) -> None:
        self.steps.append(step)

    def to_payload(self) -> list[dict[str, Any]]:
        return [step.to_dict() for step in self.steps]

    def compact_transcript(self, max_chars_per_step: int = 1800) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for step in self.steps:
            output = step.output_text
            if len(output) > max_chars_per_step:
                output = output[: max(0, max_chars_per_step - 3)].rstrip() + "..."
            compact.append(
                {
                    "turn_id": step.turn_id,
                    "agent_id": step.agent_id,
                    "role": step.role,
                    "retrieved_memory_ids": step.retrieved_memory_ids,
                    "output_text": output,
                    "verifier_score": step.verifier_score,
                }
            )
        return compact

