from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentRole:
    agent_id: str
    role: str
    contract: str
    output_contract: str


DEFAULT_ROLES: tuple[AgentRole, ...] = (
    AgentRole(
        agent_id="planner",
        role="Planner",
        contract=(
            "You decompose the task into a compact interface contract and execution plan. "
            "Do not write final code unless asked; make downstream work easier."
        ),
        output_contract=(
            "Return concise JSON with keys: interface, assumptions, tests_to_cover, next_actions."
        ),
    ),
    AgentRole(
        agent_id="coder",
        role="Coder",
        contract=(
            "You implement the agreed interface. Preserve names, arguments, return types, "
            "and assumptions from the planner unless a reviewer explicitly changes them."
        ),
        output_contract=(
            "Return concise JSON with keys: implementation, notes, open_questions."
        ),
    ),
    AgentRole(
        agent_id="reviewer",
        role="Reviewer",
        contract=(
            "You inspect whether the implementation follows the agreed interface and tests. "
            "Flag integration risks and propose minimal concrete fixes."
        ),
        output_contract=(
            "Return concise JSON with keys: verdict, interface_issues, required_fixes, final_answer."
        ),
    ),
)

