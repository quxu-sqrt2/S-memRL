from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

from s_memrl.credit import LLMMCACritic
from s_memrl.memory import RetrievalRecord, SQLiteMemoryStore, apply_credit_updates
from s_memrl.utils import append_jsonl

from .agent import ChatClient, PromptAgent
from .lambda_scheduler import LambdaScheduler, LambdaSchedulerInput
from .roles import AgentRole, DEFAULT_ROLES
from .trajectory import EpisodeTrajectory
from .verifier import VerificationResult, verify_toy_task


@dataclass(frozen=True)
class EpisodeRunResult:
    trajectory: EpisodeTrajectory
    retrieval_records: list[RetrievalRecord]
    verification: VerificationResult
    critic_warnings: list[str]
    update_warnings: list[str]
    promoted_memory_ids: list[str]
    demoted_memory_ids: list[str]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.trajectory.task_id,
            "episode_id": self.trajectory.episode_id,
            "global_reward": self.verification.score,
            "passed": self.verification.passed,
            "issues": self.verification.issues,
            "critic_warnings": self.critic_warnings,
            "update_warnings": self.update_warnings,
            "promoted_memory_ids": self.promoted_memory_ids,
            "demoted_memory_ids": self.demoted_memory_ids,
        }


class PromptOnlyEpisodeRunner:
    def __init__(
        self,
        *,
        chat_client: ChatClient,
        memory_store: SQLiteMemoryStore,
        roles: tuple[AgentRole, ...] = DEFAULT_ROLES,
        lambda_scheduler: LambdaScheduler | None = None,
        critic: LLMMCACritic | None = None,
        output_dir: str | Path | None = None,
        top_k: int = 3,
        alpha: float = 0.45,
        q_floor: float | None = -0.8,
    ):
        self.chat_client = chat_client
        self.memory_store = memory_store
        self.roles = roles
        self.lambda_scheduler = lambda_scheduler or LambdaScheduler()
        self.critic = critic or LLMMCACritic(chat_client)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.top_k = top_k
        self.alpha = alpha
        self.q_floor = q_floor

    def run_task(
        self,
        *,
        task_id: str,
        episode_id: str,
        task_prompt: str,
        expected_terms: list[str],
        token_used_ratio: float = 0.0,
        conflict_count: int = 0,
    ) -> EpisodeRunResult:
        trajectory = EpisodeTrajectory(task_id=task_id, episode_id=episode_id)
        retrieval_records: list[RetrievalRecord] = []
        shared_context = ""

        for turn_id, role in enumerate(self.roles, start=1):
            phase = _phase_for_role(role.role)
            social_lambda = self.lambda_scheduler.compute(
                LambdaSchedulerInput(
                    turn_id=turn_id,
                    max_turns=len(self.roles),
                    token_used_ratio=token_used_ratio,
                    conflict_count=conflict_count,
                    phase=phase,
                )
            )
            agent = PromptAgent(
                role=role,
                chat_client=self.chat_client,
                memory_store=self.memory_store,
                top_k=self.top_k,
                alpha=self.alpha,
                q_floor=self.q_floor,
            )
            result = agent.run(
                task_id=task_id,
                episode_id=episode_id,
                turn_id=turn_id,
                task_prompt=task_prompt,
                shared_context=shared_context,
                social_lambda=social_lambda,
            )
            trajectory.append(result.step)
            retrieval_records.append(result.retrieval)
            shared_context = _append_shared_context(shared_context, role.role, result.step.output_text)

        verification = verify_toy_task(trajectory, expected_terms)
        critic_result = self.critic.evaluate(
            _critic_payload(trajectory, verification),
            [role.agent_id for role in self.roles],
        )
        private_rewards = {role.agent_id: verification.score for role in self.roles}
        update_result = apply_credit_updates(
            store=self.memory_store,
            retrieval_records=retrieval_records,
            critic_result=critic_result,
            private_rewards=private_rewards,
        )
        episode_result = EpisodeRunResult(
            trajectory=trajectory,
            retrieval_records=retrieval_records,
            verification=verification,
            critic_warnings=critic_result.warnings,
            update_warnings=update_result.warnings,
            promoted_memory_ids=[item.memory_id for item in update_result.promoted],
            demoted_memory_ids=[item.memory_id for item in update_result.demoted],
        )
        self._write_outputs(episode_result)
        return episode_result

    def _write_outputs(self, result: EpisodeRunResult) -> None:
        if self.output_dir is None:
            return
        trajectories_dir = self.output_dir / "trajectories"
        trajectories_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = trajectories_dir / f"{result.trajectory.episode_id}.jsonl"
        for step in result.trajectory.steps:
            append_jsonl(trajectory_path, step.to_dict())
        retrieval_path = self.output_dir / "retrieval_logs.jsonl"
        for record in result.retrieval_records:
            append_jsonl(retrieval_path, record.to_dict())
        append_jsonl(self.output_dir / "episode_summaries.jsonl", result.to_summary_dict())


def _phase_for_role(role: str) -> str:
    if role == "Planner":
        return "planning"
    if role == "Coder":
        return "implementation"
    return "review"


def _append_shared_context(existing: str, role: str, output: str) -> str:
    new_block = f"{role} output:\n{output}"
    return f"{existing}\n\n{new_block}".strip() if existing else new_block


def _critic_payload(trajectory: EpisodeTrajectory, verification: VerificationResult) -> dict[str, Any]:
    return {
        "task_id": trajectory.task_id,
        "episode_id": trajectory.episode_id,
        "global_reward": verification.score,
        "verification": {
            "passed": verification.passed,
            "issues": verification.issues,
        },
        "agents": [
            {"agent_id": step.agent_id, "role": step.role}
            for step in trajectory.steps
        ],
        "trajectory": trajectory.compact_transcript(),
    }

