from __future__ import annotations

from dataclasses import dataclass, field

from .trajectory import EpisodeTrajectory


@dataclass(frozen=True)
class VerificationResult:
    score: float
    passed: bool
    issues: list[str] = field(default_factory=list)


def verify_toy_task(trajectory: EpisodeTrajectory, expected_terms: list[str]) -> VerificationResult:
    transcript = "\n".join(step.output_text.lower() for step in trajectory.steps)
    issues: list[str] = []
    for term in expected_terms:
        if term.lower() not in transcript:
            issues.append(f"Missing expected term: {term}")
    if not trajectory.steps:
        issues.append("No agent steps were produced")
    score = 1.0 if not issues else max(0.0, 1.0 - 0.25 * len(issues))
    return VerificationResult(score=score, passed=not issues, issues=issues)

