from __future__ import annotations

from pathlib import Path

import pytest

from s_memrl.memory import MemoryItem, SQLiteMemoryStore


def test_sqlite_store_add_get_round_trip(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    item = MemoryItem(
        memory_id="M001",
        role="Planner",
        intent="plan an implementation",
        experience="Return a compact handoff.",
        q_private=0.2,
        q_social=0.6,
        tags=["handoff"],
        metadata={"source": "test"},
    )
    store.add(item)

    restored = store.get("M001")
    assert restored.memory_id == "M001"
    assert restored.q_social == 0.6
    assert restored.tags == ["handoff"]
    assert restored.metadata == {"source": "test"}


def test_sqlite_store_visibility_rules(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M-private",
            role="Planner",
            intent="planner intent",
            experience="planner only",
        )
    )
    store.add(
        MemoryItem(
            memory_id="M-shared",
            role="Reviewer",
            intent="reviewer intent",
            experience="shared protocol",
            tier="SHARED",
        )
    )

    visible_to_coder = store.list_visible("Coder")
    assert [item.memory_id for item in visible_to_coder] == ["M-shared"]

    visible_to_planner = store.list_visible("Planner")
    assert [item.memory_id for item in visible_to_planner] == ["M-private", "M-shared"]


def test_update_q_updates_axes_independently(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M001",
            role="Coder",
            intent="write code",
            experience="follow API",
            q_private=0.0,
            q_social=0.5,
        )
    )

    updated = store.update_q("M001", r_private=1.0, lr_private=0.3)
    assert updated.q_private == pytest.approx(0.3)
    assert updated.q_social == pytest.approx(0.5)
    assert updated.visits == 1

    updated = store.update_q("M001", r_social=-0.5, lr_social=0.2)
    assert updated.q_private == pytest.approx(0.3)
    assert updated.q_social == pytest.approx(0.3)
    assert updated.visits == 2


def test_promote_and_demote_social_tiers(tmp_path: Path):
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite")
    store.add(
        MemoryItem(
            memory_id="M-good",
            role="Planner",
            intent="plan",
            experience="clear handoff",
            q_social=0.8,
            visits=3,
        )
    )
    store.add(
        MemoryItem(
            memory_id="M-bad",
            role="Coder",
            intent="code",
            experience="ignore interface",
            q_social=-0.6,
            tier="SHARED",
        )
    )

    promoted = store.promote_shared(social_threshold=0.75, min_visits=3)
    assert [item.memory_id for item in promoted] == ["M-good"]
    assert store.get("M-good").tier == "SHARED"

    demoted = store.demote_low_social(social_threshold=-0.4)
    assert [item.memory_id for item in demoted] == ["M-bad"]
    bad = store.get("M-bad")
    assert bad.tier == "PRIVATE"
    assert "low_social_utility" in bad.tags

