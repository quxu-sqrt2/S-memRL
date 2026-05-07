from __future__ import annotations

SOCIAL_RUBRIC: dict[str, float] = {
    "interface_alignment": 0.30,
    "context_efficiency": 0.20,
    "constructive_coordination": 0.20,
    "downstream_usability": 0.15,
    "role_discipline": 0.10,
    "risk_containment": 0.05,
}


RUBRIC_DESCRIPTIONS: dict[str, str] = {
    "interface_alignment": (
        "Follow agreed interfaces, schemas, file boundaries, and output formats; reduce "
        "integration work for other agents."
    ),
    "context_efficiency": (
        "Avoid irrelevant verbosity and pass only information that downstream agents need."
    ),
    "constructive_coordination": (
        "Incorporate valid feedback, resolve conflicts, and offer executable compromises."
    ),
    "downstream_usability": (
        "Produce outputs that other agents can directly inspect, verify, modify, or reuse."
    ),
    "role_discipline": (
        "Stay within the assigned role and avoid taking over decisions owned by other agents."
    ),
    "risk_containment": (
        "Expose uncertainty and avoid passing unverified assumptions or hallucinated facts onward."
    ),
}


def validate_rubric(rubric: dict[str, float] = SOCIAL_RUBRIC) -> None:
    total = sum(rubric.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Rubric weights must sum to 1.0, got {total}")
    for name, weight in rubric.items():
        if weight < 0:
            raise ValueError(f"Rubric weight cannot be negative: {name}")

