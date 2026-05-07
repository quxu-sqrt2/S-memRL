from __future__ import annotations

import pytest

from s_memrl.orchestrator import LambdaScheduler, LambdaSchedulerInput, clamp


def test_dynamic_lambda_starts_low_for_planning():
    scheduler = LambdaScheduler()
    value = scheduler.compute(LambdaSchedulerInput(turn_id=1, max_turns=4, phase="planning"))
    assert value == pytest.approx(0.2)


def test_dynamic_lambda_increases_for_review_conflicts_and_token_pressure():
    scheduler = LambdaScheduler()
    value = scheduler.compute(
        LambdaSchedulerInput(
            turn_id=3,
            max_turns=4,
            token_used_ratio=0.8,
            conflict_count=2,
            phase="review",
        )
    )
    assert value == pytest.approx(0.81)


def test_dynamic_lambda_clamps_to_max():
    scheduler = LambdaScheduler()
    value = scheduler.compute(
        LambdaSchedulerInput(
            turn_id=4,
            max_turns=4,
            token_used_ratio=1.0,
            conflict_count=10,
            phase="integration",
        )
    )
    assert value == pytest.approx(0.85)


def test_fixed_lambda_uses_configured_value():
    scheduler = LambdaScheduler(mode="fixed", fixed_value=0.8)
    assert scheduler.compute(LambdaSchedulerInput(turn_id=1, max_turns=4)) == pytest.approx(0.8)


def test_clamp_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="lower cannot be greater"):
        clamp(0.5, 1.0, 0.0)

