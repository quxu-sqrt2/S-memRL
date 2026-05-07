from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Phase = Literal["planning", "implementation", "integration", "review"]


@dataclass(frozen=True)
class LambdaSchedulerInput:
    turn_id: int
    max_turns: int
    token_used_ratio: float = 0.0
    conflict_count: int = 0
    phase: Phase = "planning"


@dataclass(frozen=True)
class LambdaScheduler:
    min_lambda: float = 0.2
    max_lambda: float = 0.85
    mode: str = "dynamic"
    fixed_value: float | None = None

    def compute(self, value: LambdaSchedulerInput) -> float:
        if self.mode == "fixed":
            if self.fixed_value is None:
                raise ValueError("fixed_value is required when mode='fixed'")
            return clamp(self.fixed_value, self.min_lambda, self.max_lambda)
        if self.mode != "dynamic":
            raise ValueError(f"Unsupported lambda scheduler mode: {self.mode}")

        token_ratio = clamp(value.token_used_ratio, 0.0, 1.0)
        conflict_count = max(0, int(value.conflict_count))
        phase_boost = 0.25 if value.phase in {"integration", "review"} else 0.0
        token_boost = 0.25 * token_ratio
        conflict_boost = min(0.25, 0.08 * conflict_count)
        return clamp(
            self.min_lambda + phase_boost + token_boost + conflict_boost,
            self.min_lambda,
            self.max_lambda,
        )


def clamp(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        raise ValueError("lower cannot be greater than upper")
    return max(lower, min(upper, float(value)))

