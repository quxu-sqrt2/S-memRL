from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from s_memrl.llm.openai_client import ChatResponse
from s_memrl.memory import MemoryItem, SQLiteMemoryStore
from s_memrl.orchestrator import DEFAULT_ROLES, PromptAgent


@dataclass
class CapturingChatClient:
    content: str
    messages: list[dict[str, str]] | None = None

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):  # noqa: ANN001
        self.messages = messages
        return ChatResponse(
            content=self.content,
            model=model or "fake-model",
            usage={"prompt_tokens": 12, "completion_tokens": 5},
        )


def test_prompt_agent_retrieves_memory_and_records_step(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M001",
            role="Planner",
            intent="Planner compact handoff interface",
            experience="Use compact JSON handoff.",
            q_private=0.4,
            q_social=0.9,
        )
    )
    client = CapturingChatClient(content='{"interface": "normalize(text)", "next_actions": []}')
    agent = PromptAgent(
        role=DEFAULT_ROLES[0],
        chat_client=client,
        memory_store=store,
        top_k=1,
        alpha=1.0,
        model="fake-model",
    )

    result = agent.run(
        task_id="T001",
        episode_id="E001",
        turn_id=1,
        task_prompt="Plan a whitespace normalization function.",
        shared_context="",
        social_lambda=1.0,
    )

    assert result.step.agent_id == "planner"
    assert result.step.retrieved_memory_ids == ["M001"]
    assert result.step.token_in == 12
    assert result.retrieval.selected_memory_ids == ["M001"]
    assert client.messages is not None
    assert "Relevant prior collaboration memories" in client.messages[0]["content"]
    assert "Use English only" in client.messages[0]["content"]

