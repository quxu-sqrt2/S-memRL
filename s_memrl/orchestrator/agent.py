from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from s_memrl.llm.openai_client import ChatResponse
from s_memrl.memory import (
    RetrievalRecord,
    SQLiteMemoryStore,
    format_memory_block,
    select_memories,
)

from .roles import AgentRole
from .trajectory import AgentStep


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


@dataclass(frozen=True)
class AgentRunResult:
    step: AgentStep
    retrieval: RetrievalRecord


class PromptAgent:
    def __init__(
        self,
        *,
        role: AgentRole,
        chat_client: ChatClient,
        memory_store: SQLiteMemoryStore,
        top_k: int = 3,
        alpha: float = 0.45,
        q_floor: float | None = -0.8,
        experience_char_limit: int = 800,
        model: str | None = None,
        temperature: float = 0.2,
    ):
        self.role = role
        self.chat_client = chat_client
        self.memory_store = memory_store
        self.top_k = top_k
        self.alpha = alpha
        self.q_floor = q_floor
        self.experience_char_limit = experience_char_limit
        self.model = model
        self.temperature = temperature

    def run(
        self,
        *,
        task_id: str,
        episode_id: str,
        turn_id: int,
        task_prompt: str,
        shared_context: str,
        social_lambda: float,
    ) -> AgentRunResult:
        query = self._build_query(task_prompt=task_prompt, shared_context=shared_context)
        candidates = self.memory_store.list_visible(self.role.role)
        selected = select_memories(
            query=query,
            role=self.role.role,
            candidates=candidates,
            top_k=self.top_k,
            alpha=self.alpha,
            social_lambda=social_lambda,
            q_floor=self.q_floor,
            epsilon=0.0,
        )
        memory_block = format_memory_block(
            selected,
            experience_char_limit=self.experience_char_limit,
        )
        messages = [
            {"role": "system", "content": self._system_prompt(memory_block)},
            {"role": "user", "content": self._user_prompt(task_prompt, shared_context)},
        ]
        response = self.chat_client.chat(
            messages,
            model=self.model,
            temperature=self.temperature,
        )
        usage = response.usage or {}
        retrieved_ids = [scored.item.memory_id for scored in selected]
        step = AgentStep(
            task_id=task_id,
            episode_id=episode_id,
            turn_id=turn_id,
            agent_id=self.role.agent_id,
            role=self.role.role,
            input_context=shared_context,
            retrieved_memory_ids=retrieved_ids,
            output_text=response.content,
            token_in=_usage_value(usage, "prompt_tokens"),
            token_out=_usage_value(usage, "completion_tokens"),
            metadata={"model": response.model},
        )
        retrieval = RetrievalRecord(
            task_id=task_id,
            episode_id=episode_id,
            turn_id=turn_id,
            agent_id=self.role.agent_id,
            role=self.role.role,
            query=query,
            social_lambda=social_lambda,
            selected_memory_ids=retrieved_ids,
            candidate_scores=[scored.to_log_dict() for scored in selected],
        )
        return AgentRunResult(step=step, retrieval=retrieval)

    def _system_prompt(self, memory_block: str) -> str:
        return "\n\n".join(
            [
                f"Role: {self.role.role}",
                self.role.contract,
                memory_block,
                self.role.output_contract,
                "Use English only. Be compact and do not reveal hidden reasoning.",
            ]
        )

    def _user_prompt(self, task_prompt: str, shared_context: str) -> str:
        return "\n\n".join(
            [
                f"Task:\n{task_prompt}",
                f"Current shared context:\n{shared_context or '(empty)'}",
            ]
        )

    def _build_query(self, *, task_prompt: str, shared_context: str) -> str:
        return f"{self.role.role}\n{task_prompt}\n{shared_context}".strip()


def _usage_value(usage: dict, key: str) -> int | None:
    value = usage.get(key)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

