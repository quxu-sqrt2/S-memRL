from __future__ import annotations

import pytest

from s_memrl.memory import MemoryItem, ScoredMemory


def test_memory_item_defaults_and_visibility():
    item = MemoryItem(
        memory_id="M001",
        role="Planner",
        intent="plan a code task",
        experience="Use a concise handoff.",
    )
    assert item.q_private == 0.0
    assert item.q_social == 0.0
    assert item.tier == "PRIVATE"
    assert item.is_visible_to("Planner")
    assert not item.is_visible_to("Coder")


def test_shared_memory_visible_to_other_roles():
    item = MemoryItem(
        memory_id="M001",
        role="Planner",
        intent="plan a code task",
        experience="Use a concise handoff.",
        tier="SHARED",
    )
    assert item.is_visible_to("Coder")


def test_memory_item_rejects_invalid_tier():
    with pytest.raises(ValueError, match="Invalid memory tier"):
        MemoryItem(
            memory_id="M001",
            role="Planner",
            intent="plan",
            experience="handoff",
            tier="PUBLIC",  # type: ignore[arg-type]
        )


def test_memory_item_round_trip_dict():
    item = MemoryItem(
        memory_id="M001",
        role="Reviewer",
        intent="review code",
        experience="Flag schema drift.",
        q_private=0.1,
        q_social=0.7,
        tags=["alignment"],
        metadata={"source": "unit-test"},
    )
    restored = MemoryItem.from_dict(item.to_dict())
    assert restored == item


def test_scored_memory_log_dict():
    item = MemoryItem(
        memory_id="M001",
        role="Planner",
        intent="plan",
        experience="handoff",
        q_private=0.4,
        q_social=0.8,
        tier="SHARED",
    )
    log = ScoredMemory(item=item, similarity=0.5, utility=0.7, score=0.6).to_log_dict()
    assert log["memory_id"] == "M001"
    assert log["q_social"] == 0.8
    assert log["score"] == 0.6

