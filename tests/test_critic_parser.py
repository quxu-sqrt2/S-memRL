from __future__ import annotations

import pytest

from s_memrl.credit.parser import parse_critic_response
from s_memrl.credit.prompts import CRITIC_SYSTEM_PROMPT, build_critic_user_prompt
from s_memrl.credit.rubric import SOCIAL_RUBRIC, validate_rubric


def test_social_rubric_sums_to_one():
    validate_rubric(SOCIAL_RUBRIC)


def test_build_critic_prompt_mentions_social_not_correctness():
    prompt = build_critic_user_prompt(
        {
            "task_id": "T001",
            "global_reward": 1.0,
            "agents": [{"agent_id": "planner", "role": "Planner"}],
            "trajectory": [],
        }
    )
    assert "Assign r_social" in prompt
    assert "interface_alignment" in prompt
    assert "Correctness is represented separately" in CRITIC_SYSTEM_PROMPT


def test_parse_critic_response_clips_scores_and_preserves_rationale():
    text = """
    ```json
    {
      "agents": {
        "planner": {
          "r_social": 2.0,
          "subscores": {
            "interface_alignment": 0.8,
            "context_efficiency": 0.7,
            "constructive_coordination": 0.6,
            "downstream_usability": 0.5,
            "role_discipline": 0.4,
            "risk_containment": -2
          },
          "rationale": "Clear handoff."
        }
      }
    }
    ```
    """
    parsed = parse_critic_response(text, ["planner"])
    credit = parsed.agents["planner"]
    assert credit.r_social == 1.0
    assert credit.subscores["risk_containment"] == -1.0
    assert credit.rationale == "Clear handoff."


def test_parse_critic_response_fills_missing_agents():
    parsed = parse_critic_response('{"agents": {}}', ["planner", "coder"])
    assert parsed.agents["planner"].missing
    assert parsed.agents["planner"].r_social == 0.0
    assert "Missing critic score for agent: planner" in parsed.warnings
    assert parsed.agents["coder"].missing


def test_parse_critic_response_rejects_non_numeric_score():
    with pytest.raises(ValueError, match="Expected numeric value"):
        parse_critic_response(
            '{"agents": {"planner": {"r_social": "high", "subscores": {}}}}',
            ["planner"],
        )

