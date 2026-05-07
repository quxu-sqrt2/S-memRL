from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from s_memrl.llm.openai_client import ChatResponse
from s_memrl.memory import MemoryItem, SQLiteMemoryStore
from s_memrl.orchestrator import PromptOnlyEpisodeRunner


@dataclass
class ScriptedChatClient:
    responses: list[str]
    calls: int = 0

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):  # noqa: ANN001
        self.calls += 1
        content = self.responses.pop(0)
        return ChatResponse(
            content=content,
            model=model or "fake",
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )


def test_episode_runner_completes_toy_loop_and_updates_memory(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    for role, memory_id in [
        ("Planner", "M-planner"),
        ("Coder", "M-coder"),
        ("Reviewer", "M-reviewer"),
    ]:
        store.add(
            MemoryItem(
                memory_id=memory_id,
                role=role,
                intent=f"{role} compact interface whitespace normalize",
                experience="Use compact JSON and preserve the agreed function name.",
                q_private=0.2,
                q_social=0.4,
            )
        )

    client = ScriptedChatClient(
        responses=[
            '{"interface": "normalize_whitespace(text)", "tests_to_cover": ["spaces"]}',
            '{"implementation": "def normalize_whitespace(text): return \\" \\".join(text.split())"}',
            '{"verdict": "pass", "final_answer": "normalize_whitespace handles spaces"}',
            (
                '{"agents": {'
                '"planner": {"r_social": 0.8, "subscores": {}, "rationale": "clear"},'
                '"coder": {"r_social": 0.7, "subscores": {}, "rationale": "followed"},'
                '"reviewer": {"r_social": 0.6, "subscores": {}, "rationale": "checked"}'
                "}}"
            ),
        ]
    )
    runner = PromptOnlyEpisodeRunner(
        chat_client=client,
        memory_store=store,
        output_dir=tmp_path / "results",
        top_k=1,
        alpha=0.45,
    )

    result = runner.run_task(
        task_id="toy_001",
        episode_id="episode_001",
        task_prompt="Implement normalize_whitespace for compact whitespace handling.",
        expected_terms=["normalize_whitespace", "spaces"],
    )

    assert result.verification.passed
    assert len(result.trajectory.steps) == 3
    assert len(result.retrieval_records) == 3
    assert client.calls == 4
    assert store.get("M-planner").q_social > 0.4
    assert store.get("M-coder").q_private > 0.2
    assert (tmp_path / "results" / "trajectories" / "episode_001.jsonl").exists()
    assert (tmp_path / "results" / "retrieval_logs.jsonl").exists()
    assert (tmp_path / "results" / "episode_summaries.jsonl").exists()

