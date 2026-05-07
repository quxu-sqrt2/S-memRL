from __future__ import annotations

from random import Random

import pytest

from s_memrl.memory import MemoryItem, select_memories, token_cosine_similarity


def _mem(
    memory_id: str,
    *,
    role: str = "Planner",
    intent: str = "plan code interface",
    q_private: float,
    q_social: float,
    tier: str = "PRIVATE",
) -> MemoryItem:
    return MemoryItem(
        memory_id=memory_id,
        role=role,
        intent=intent,
        experience="Use a compact interface handoff.",
        q_private=q_private,
        q_social=q_social,
        tier=tier,  # type: ignore[arg-type]
    )


def test_token_cosine_similarity():
    assert token_cosine_similarity("compact json handoff", "compact json handoff") == pytest.approx(
        1.0
    )
    assert token_cosine_similarity("compact json handoff", "database migration") == 0.0


def test_social_lambda_zero_prefers_private_utility():
    candidates = [
        _mem("high-private", q_private=0.9, q_social=-0.2),
        _mem("high-social", q_private=0.1, q_social=0.9),
    ]
    selected = select_memories(
        "plan code interface",
        "Planner",
        candidates,
        top_k=1,
        alpha=1.0,
        social_lambda=0.0,
        epsilon=0.0,
    )
    assert selected[0].item.memory_id == "high-private"


def test_social_lambda_one_prefers_social_utility():
    candidates = [
        _mem("high-private", q_private=0.9, q_social=-0.2),
        _mem("high-social", q_private=0.1, q_social=0.9),
    ]
    selected = select_memories(
        "plan code interface",
        "Planner",
        candidates,
        top_k=1,
        alpha=1.0,
        social_lambda=1.0,
        epsilon=0.0,
    )
    assert selected[0].item.memory_id == "high-social"


def test_private_memory_does_not_leak_across_roles():
    candidates = [
        _mem("planner-private", role="Planner", q_private=1.0, q_social=1.0),
        _mem("shared-review", role="Reviewer", q_private=0.1, q_social=0.1, tier="SHARED"),
    ]
    selected = select_memories(
        "plan code interface",
        "Coder",
        candidates,
        top_k=5,
        alpha=1.0,
        social_lambda=0.0,
        epsilon=0.0,
    )
    assert [item.item.memory_id for item in selected] == ["shared-review"]


def test_high_lambda_suppresses_high_similarity_low_social_memory():
    high_similarity_low_social = _mem(
        "similar-but-selfish",
        intent="plan code interface compact handoff",
        q_private=0.9,
        q_social=-0.8,
    )
    lower_similarity_high_social = _mem(
        "less-similar-but-collaborative",
        intent="coordinate reviewer feedback",
        q_private=0.2,
        q_social=0.9,
        tier="SHARED",
    )
    selected = select_memories(
        "plan code interface compact handoff",
        "Planner",
        [high_similarity_low_social, lower_similarity_high_social],
        top_k=1,
        alpha=0.8,
        social_lambda=1.0,
        epsilon=0.0,
    )
    assert selected[0].item.memory_id == "less-similar-but-collaborative"


def test_q_floor_limits_negative_utility():
    candidates = [_mem("bad", q_private=-10.0, q_social=-10.0)]
    selected = select_memories(
        "plan",
        "Planner",
        candidates,
        top_k=1,
        alpha=1.0,
        social_lambda=0.5,
        q_floor=-0.8,
    )
    assert selected[0].utility == pytest.approx(-0.8)


def test_epsilon_random_path_is_seedable():
    candidates = [
        _mem("a", q_private=0.9, q_social=0.9),
        _mem("b", q_private=0.8, q_social=0.8),
        _mem("c", q_private=0.7, q_social=0.7),
    ]
    first = select_memories(
        "plan",
        "Planner",
        candidates,
        top_k=2,
        alpha=1.0,
        social_lambda=0.0,
        epsilon=1.0,
        rng=Random(42),
    )
    second = select_memories(
        "plan",
        "Planner",
        candidates,
        top_k=2,
        alpha=1.0,
        social_lambda=0.0,
        epsilon=1.0,
        rng=Random(42),
    )
    assert [item.item.memory_id for item in first] == [item.item.memory_id for item in second]

