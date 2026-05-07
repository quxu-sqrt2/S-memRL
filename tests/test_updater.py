from __future__ import annotations

from pathlib import Path

import pytest

from s_memrl.credit.parser import AgentCredit, CriticParseResult
from s_memrl.memory import MemoryItem, RetrievalRecord, SQLiteMemoryStore, apply_credit_updates


def _record(agent_id: str, memory_ids: list[str]) -> RetrievalRecord:
    return RetrievalRecord(
        task_id="T001",
        episode_id="E001",
        turn_id=1,
        agent_id=agent_id,
        role="Planner",
        query="plan",
        social_lambda=0.5,
        selected_memory_ids=memory_ids,
        candidate_scores=[],
    )


def test_apply_credit_updates_private_and_social_axes(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M001",
            role="Planner",
            intent="plan",
            experience="handoff",
            q_private=0.0,
            q_social=0.0,
        )
    )
    critic = CriticParseResult(
        agents={"planner": AgentCredit(agent_id="planner", r_social=1.0)}
    )

    result = apply_credit_updates(
        store=store,
        retrieval_records=[_record("planner", ["M001"])],
        critic_result=critic,
        private_rewards={"planner": 0.5},
        lr_private=0.2,
        lr_social=0.3,
        promote_social_threshold=0.9,
    )

    assert len(result.updated) == 1
    updated = store.get("M001")
    assert updated.q_private == pytest.approx(0.1)
    assert updated.q_social == pytest.approx(0.3)
    assert updated.visits == 1


def test_apply_credit_updates_deduplicates_agent_memory_pairs(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(memory_id="M001", role="Planner", intent="plan", experience="handoff")
    )
    critic = CriticParseResult(
        agents={"planner": AgentCredit(agent_id="planner", r_social=1.0)}
    )

    result = apply_credit_updates(
        store=store,
        retrieval_records=[_record("planner", ["M001", "M001"])],
        critic_result=critic,
        private_rewards={"planner": 1.0},
    )

    assert len(result.updated) == 1
    assert store.get("M001").visits == 1


def test_apply_credit_updates_warns_on_missing_memory_and_credit(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    critic = CriticParseResult(agents={})

    result = apply_credit_updates(
        store=store,
        retrieval_records=[_record("planner", ["missing"])],
        critic_result=critic,
    )

    assert "Missing social credit for retrieval agent: planner" in result.warnings
    assert "Retrieved memory not found during update: missing" in result.warnings


def test_apply_credit_updates_promotes_and_demotes(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M-good",
            role="Planner",
            intent="plan",
            experience="handoff",
            q_social=0.8,
            visits=3,
        )
    )
    store.add(
        MemoryItem(
            memory_id="M-bad",
            role="Planner",
            intent="plan",
            experience="verbose conflict",
            q_social=-0.5,
            tier="SHARED",
        )
    )

    result = apply_credit_updates(
        store=store,
        retrieval_records=[],
        critic_result=CriticParseResult(agents={}),
        promote_social_threshold=0.75,
        promote_min_visits=3,
        demote_social_threshold=-0.4,
    )

    assert [item.memory_id for item in result.promoted] == ["M-good"]
    assert [item.memory_id for item in result.demoted] == ["M-bad"]
    assert store.get("M-good").tier == "SHARED"
    assert store.get("M-bad").tier == "PRIVATE"

