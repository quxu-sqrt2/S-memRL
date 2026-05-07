from __future__ import annotations

from s_memrl.memory import MemoryItem, ScoredMemory, format_memory_block
from s_memrl.orchestrator import AgentStep, EpisodeTrajectory


def test_format_memory_block_handles_empty_list():
    assert "None" in format_memory_block([])


def test_format_memory_block_truncates_experience():
    item = MemoryItem(
        memory_id="M001",
        role="Planner",
        intent="plan",
        experience="x" * 100,
        q_private=0.2,
        q_social=0.8,
        tier="SHARED",
    )
    block = format_memory_block(
        [ScoredMemory(item=item, similarity=0.5, utility=0.7, score=0.6)],
        experience_char_limit=10,
    )
    assert "[Memory M001]" in block
    assert "Social utility: 0.800" in block
    assert "xxxxxxx..." in block


def test_episode_trajectory_compact_transcript():
    trajectory = EpisodeTrajectory(task_id="T001", episode_id="E001")
    trajectory.append(
        AgentStep(
            task_id="T001",
            episode_id="E001",
            turn_id=1,
            agent_id="planner",
            role="Planner",
            input_context="task",
            retrieved_memory_ids=["M001"],
            output_text="a" * 20,
        )
    )
    compact = trajectory.compact_transcript(max_chars_per_step=8)
    assert compact[0]["output_text"] == "aaaaa..."
    assert compact[0]["retrieved_memory_ids"] == ["M001"]

