from __future__ import annotations

from typing import Any
import json

from .rubric import RUBRIC_DESCRIPTIONS, SOCIAL_RUBRIC


CRITIC_SYSTEM_PROMPT = """You are a credit assignment critic for a prompt-only multi-agent system.

Your job is to assign social collaboration credit, not task correctness credit.
Correctness is represented separately by the global reward and verifier scores.

Reward behavior that helps other agents coordinate, integrate, verify, and continue the task.
Penalize behavior that is verbose, conflicting, role-violating, hard to integrate, or risky.

Return valid JSON only. Do not include Markdown, prose, or hidden reasoning.
"""


def build_critic_user_prompt(payload: dict[str, Any]) -> str:
    enriched = dict(payload)
    enriched.setdefault("rubric", SOCIAL_RUBRIC)
    enriched.setdefault("rubric_descriptions", RUBRIC_DESCRIPTIONS)
    return (
        "Assign r_social in [-1.0, 1.0] for each listed agent using the schema below.\n"
        "Required output schema:\n"
        "{\n"
        '  "agents": {\n'
        '    "<agent_id>": {\n'
        '      "r_social": 0.0,\n'
        '      "subscores": {\n'
        '        "interface_alignment": 0.0,\n'
        '        "context_efficiency": 0.0,\n'
        '        "constructive_coordination": 0.0,\n'
        '        "downstream_usability": 0.0,\n'
        '        "role_discipline": 0.0,\n'
        '        "risk_containment": 0.0\n'
        '      },\n'
        '      "rationale": "short evidence statement"\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        "Evaluation payload:\n"
        f"{json.dumps(enriched, ensure_ascii=False, sort_keys=True)}"
    )

