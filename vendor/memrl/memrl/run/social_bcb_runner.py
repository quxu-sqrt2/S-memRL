"""
S-MemRL BigCodeBench runner.

This runner keeps the original MemRL BigCodeBench training/evaluation loop intact
and only replaces the single-agent code generation step with a lightweight
Planner -> Coder -> Reviewer rollout. Memory retrieval, official BigCodeBench
evaluation, Q updates, memory writing, train/val split, and checkpointing stay in
the upstream BCBRunner path for the first integration milestone.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.run.bcb_runner import BCBRunner, DEFAULT_SYSTEM_PROMPT


logger = logging.getLogger(__name__)

SOCIAL_TRACE_SCHEMA = "s_memrl.social_bcb_trace.v1"
SOCIAL_TRACE_JSON_MARKER = "[S-MEMRL TRACE JSON]"
SOCIAL_TRACE_TEXT_MARKER = "[S-MEMRL TRACE TEXT]"


SOCIAL_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT
    + """

S-MemRL multi-agent protocol:
- Planner extracts constraints, edge cases, and implementation risks.
- Coder implements the complete solution using the Planner's plan.
- Reviewer checks the Coder's solution against the task and returns the final code.
- The final answer must preserve the required function signature exactly.
"""
)


PLANNER_PROMPT = """You are the Planner in a multi-agent coding team.

Read the BigCodeBench task and produce a compact implementation plan. Do not write
the final code. Focus on:
- required signature/imports/constants
- return type and exact exception behavior
- edge cases hidden tests are likely to check
- implementation steps the Coder should follow

Return concise bullet points only.
"""


CODER_PROMPT = """You are the Coder in a multi-agent coding team.

Use the Planner's notes to write the complete Python solution for the current
BigCodeBench task. Preserve the required code prefix, imports, constants,
function name, parameters, return type, and exception behavior.

Return exactly one fenced ```python code block and no prose.
"""


REVIEWER_PROMPT = """You are the Reviewer in a multi-agent coding team.

Review the task, the Planner's notes, and the Coder's solution. If the solution is
correct, repeat it unchanged. If it is wrong or incomplete, return a corrected
complete solution.

Return exactly one fenced ```python code block and no prose.
"""


class SocialBCBRunner(BCBRunner):
    """BCBRunner variant with a Planner/Coder/Reviewer generation rollout."""

    def __init__(
        self,
        *,
        enable_social_critic: bool = True,
        social_critic: Any = None,
        critic_model: str | None = None,
        critic_temperature: float = 0.0,
        critic_max_tokens: int = 4096,
        critic_max_retries: int = 1,
        **kwargs,
    ):
        self.enable_social_critic = bool(enable_social_critic)
        self.social_critic = social_critic
        self.critic_model = critic_model
        self.critic_temperature = float(critic_temperature)
        self.critic_max_tokens = int(critic_max_tokens)
        self.critic_max_retries = int(critic_max_retries)
        kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
        super().__init__(**kwargs)
        if self.enable_social_critic and self.social_critic is None:
            self.social_critic = self._build_default_social_critic()

    def _generate_raw(self, prompt: str, *, memory_context: str = "") -> str:
        planner_output = self._call_role(
            role_system_prompt=PLANNER_PROMPT,
            user_content=prompt,
            memory_context=memory_context,
        )
        coder_output = self._call_role(
            role_system_prompt=CODER_PROMPT,
            user_content=self._compose_coder_input(prompt, planner_output),
            memory_context=memory_context,
        )
        reviewer_output = self._call_role(
            role_system_prompt=REVIEWER_PROMPT,
            user_content=self._compose_reviewer_input(prompt, planner_output, coder_output),
            memory_context=memory_context,
        )

        final_source = reviewer_output or coder_output
        final_code = extract_code_from_response(final_source)
        if not final_code:
            logger.warning("S-MemRL rollout produced no extractable final code.")

        return self._compose_trace_response(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_output,
        )

    def _call_role(
        self,
        *,
        role_system_prompt: str,
        user_content: str,
        memory_context: str,
    ) -> str:
        system_parts: List[str] = []
        if self.system_prompt:
            system_parts.append(self.system_prompt)
        if role_system_prompt:
            system_parts.append(role_system_prompt)
        if memory_context:
            system_parts.append(memory_context)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(system_parts)},
            {"role": "user", "content": user_content},
        ]
        try:
            return (
                self.llm.generate(
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                or ""
            )
        except Exception:
            logger.warning("S-MemRL role generation failed", exc_info=True)
            return ""

    @staticmethod
    def _compose_coder_input(prompt: str, planner_output: str) -> str:
        return "\n\n".join(
            [
                "[TASK]",
                prompt,
                "[PLANNER NOTES]",
                planner_output or "(empty)",
            ]
        )

    @staticmethod
    def _compose_reviewer_input(prompt: str, planner_output: str, coder_output: str) -> str:
        return "\n\n".join(
            [
                "[TASK]",
                prompt,
                "[PLANNER NOTES]",
                planner_output or "(empty)",
                "[CODER SOLUTION]",
                coder_output or "(empty)",
            ]
        )

    @staticmethod
    def _compose_trace_response(
        *,
        final_code: str,
        planner_output: str,
        coder_output: str,
        reviewer_output: str,
    ) -> str:
        # Keep the final code block first because the upstream BCB runner extracts
        # the first fenced code block from raw_response.
        trace = build_social_trace_payload(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_output,
        )
        return "\n\n".join(
            [
                "```python\n" + final_code.strip() + "\n```",
                SOCIAL_TRACE_JSON_MARKER,
                json.dumps(trace, ensure_ascii=True, separators=(",", ":")),
                SOCIAL_TRACE_TEXT_MARKER,
                "[PLANNER]",
                planner_output or "(empty)",
                "[CODER]",
                coder_output or "(empty)",
                "[REVIEWER]",
                reviewer_output or "(empty)",
            ]
        ).strip()

    def _after_task_evaluated(
        self,
        *,
        task: Dict[str, Any],
        prompt: str,
        raw_response: str,
        code: str,
        eval_res: Dict[str, Any],
        selected_ids: List[str],
        retrieved_topk_queries: Any,
        retrieval_trace: Dict[str, Any],
        epoch: int,
        phase: str,
    ) -> Dict[str, Any]:
        trace = extract_social_trace_payload(raw_response)
        if not trace:
            return {
                "sample": {"social_trace_schema": None},
                "metadata": {"social_trace_schema": None},
            }

        task_id = str(task.get("task_id", "unknown"))
        expected_agent_ids = [
            str(agent.get("agent_id"))
            for agent in trace.get("agents", [])
            if isinstance(agent, dict) and agent.get("agent_id")
        ]
        record: Dict[str, Any] = {
            "task_id": task_id,
            "epoch": epoch,
            "phase": phase,
            "eval_status": eval_res.get("status"),
            "eval_error": eval_res.get("error"),
            "global_success": eval_res.get("status") == "PASS",
            "trace_schema": trace.get("schema"),
            "final_code_present": trace.get("final_code_present"),
            "selected_memory_ids": list(selected_ids),
            "retrieval_trace": retrieval_trace,
            "agents": [],
            "warnings": [],
        }

        critic_result = None
        if self.enable_social_critic and self.social_critic is not None:
            try:
                critic_result = self.social_critic.evaluate(
                    self._build_critic_payload(
                        task=task,
                        prompt=prompt,
                        code=code,
                        eval_res=eval_res,
                        selected_ids=selected_ids,
                        retrieval_trace=retrieval_trace,
                        trace=trace,
                    ),
                    expected_agent_ids,
                )
                record["warnings"] = list(getattr(critic_result, "warnings", []) or [])
            except Exception:
                logger.warning("S-MemRL social critic failed for %s", task_id, exc_info=True)
                record["warnings"] = ["social critic call failed"]

        agents_by_id: Dict[str, Dict[str, Any]] = {
            str(agent.get("agent_id")): agent
            for agent in trace.get("agents", [])
            if isinstance(agent, dict) and agent.get("agent_id")
        }
        social_rewards: Dict[str, float] = {}
        for agent_id in expected_agent_ids:
            agent = agents_by_id.get(agent_id, {})
            credit = None
            if critic_result is not None:
                credit = getattr(critic_result, "agents", {}).get(agent_id)
            r_social = float(getattr(credit, "r_social", 0.0) if credit is not None else 0.0)
            social_rewards[agent_id] = r_social
            record["agents"].append(
                {
                    "agent_id": agent_id,
                    "role": agent.get("role"),
                    "phase": agent.get("phase"),
                    "r_social": r_social,
                    "subscores": getattr(credit, "subscores", {}) if credit is not None else {},
                    "rationale": getattr(credit, "rationale", "") if credit is not None else "",
                    "missing": bool(getattr(credit, "missing", False)) if credit is not None else True,
                }
            )

        avg_social = (
            sum(social_rewards.values()) / float(len(social_rewards))
            if social_rewards
            else 0.0
        )
        private_reward = 1.0 if eval_res.get("status") == "PASS" else -1.0
        dual_q_updates: Dict[str, Dict[str, float]] = {}
        if selected_ids and hasattr(self.mem, "update_dual_q_values"):
            try:
                dual_q_updates = self.mem.update_dual_q_values(
                    retrieved_ids=list(selected_ids),
                    r_private=private_reward,
                    r_social=avg_social,
                    source="s_memrl_social_bcb_task",
                )
            except Exception:
                logger.warning("S-MemRL dual-Q update failed for %s", task_id, exc_info=True)
                record["warnings"].append("dual-Q update failed")
        record["dual_q_updates"] = dual_q_updates

        return {
            "sample": {
                "social_trace_schema": trace.get("schema"),
                "social_credit_avg": avg_social,
                "social_credit": social_rewards,
                "social_critic_warnings": "|".join(record["warnings"]),
                "dual_q_updates": dual_q_updates,
            },
            "metadata": {
                "social_trace_schema": trace.get("schema"),
                "social_credit_avg": avg_social,
                "social_credit_by_agent": social_rewards,
                "social_critic_warnings": record["warnings"],
                "q_axes_version": "s_memrl.dual_q.v1",
                "q_private": private_reward,
                "q_social": avg_social,
                "q_social_by_agent": social_rewards,
                "q_private_source": "bigcodebench_pass_fail",
                "q_social_source": "llm_mca_trace_critic",
            },
            "logs": {"social_credit": record},
        }

    def _build_default_social_critic(self) -> Any:
        try:
            from s_memrl.credit import LLMMCACritic
        except Exception:
            logger.warning("S-MemRL critic package is unavailable", exc_info=True)
            return None

        return LLMMCACritic(
            _MemRLCriticChatClient(self.llm, max_tokens=self.critic_max_tokens),
            model=self.critic_model or self.model_name,
            temperature=self.critic_temperature,
            max_retries=self.critic_max_retries,
        )

    def _extra_run_config(self) -> Dict[str, Any]:
        return {
            "social_trace_schema": SOCIAL_TRACE_SCHEMA,
            "enable_social_critic": self.enable_social_critic,
            "critic_model": self.critic_model or self.model_name,
            "critic_temperature": self.critic_temperature,
            "critic_max_tokens": self.critic_max_tokens,
            "critic_max_retries": self.critic_max_retries,
        }

    @staticmethod
    def _build_critic_payload(
        *,
        task: Dict[str, Any],
        prompt: str,
        code: str,
        eval_res: Dict[str, Any],
        selected_ids: List[str],
        retrieval_trace: Dict[str, Any],
        trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "task": {
                "task_id": task.get("task_id"),
                "entry_point": task.get("entry_point"),
                "prompt": _truncate_for_critic(prompt, limit=3000),
            },
            "verification": {
                "status": eval_res.get("status"),
                "error": eval_res.get("error"),
                "score": 1.0 if eval_res.get("status") == "PASS" else 0.0,
            },
            "retrieval": {
                "selected_memory_ids": list(selected_ids),
                "trace": retrieval_trace,
            },
            "trajectory": {
                "schema": trace.get("schema"),
                "agents": _truncate_agents_for_critic(trace.get("agents", [])),
                "final_code_present": trace.get("final_code_present"),
                "final_code_preview": _truncate_for_critic(code, limit=1500),
            },
        }


def build_social_trace_payload(
    *,
    final_code: str,
    planner_output: str,
    coder_output: str,
    reviewer_output: str,
) -> Dict[str, Any]:
    return {
        "schema": SOCIAL_TRACE_SCHEMA,
        "final_code_present": bool((final_code or "").strip()),
        "agents": [
            {
                "agent_id": "planner",
                "role": "Planner",
                "phase": "planning",
                "output": planner_output or "",
            },
            {
                "agent_id": "coder",
                "role": "Coder",
                "phase": "implementation",
                "output": coder_output or "",
            },
            {
                "agent_id": "reviewer",
                "role": "Reviewer",
                "phase": "review",
                "output": reviewer_output or "",
            },
        ],
    }


def extract_social_trace_payload(raw_response: str) -> Dict[str, Any]:
    marker_index = raw_response.find(SOCIAL_TRACE_JSON_MARKER)
    if marker_index < 0:
        return {}

    after_marker = raw_response[marker_index + len(SOCIAL_TRACE_JSON_MARKER) :]
    for line in after_marker.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}
    return {}


def _truncate_for_critic(value: Any, *, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[...truncated for critic...]"


def _truncate_agents_for_critic(raw_agents: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_agents, list):
        return []
    agents: List[Dict[str, Any]] = []
    for raw in raw_agents:
        if not isinstance(raw, dict):
            continue
        output = str(raw.get("output", "") or "")
        agents.append(
            {
                "agent_id": raw.get("agent_id"),
                "role": raw.get("role"),
                "phase": raw.get("phase"),
                "output": _truncate_for_critic(output, limit=2500),
                "output_truncated": len(output) > 2500,
            }
        )
    return agents


@dataclass(frozen=True)
class _CriticChatResponse:
    content: str
    model: str
    usage: Dict[str, Any]


class _MemRLCriticChatClient:
    def __init__(self, llm: Any, *, max_tokens: int) -> None:
        self.llm = llm
        self.max_tokens = int(max_tokens)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> _CriticChatResponse:
        kwargs: Dict[str, Any] = {
            "temperature": 0.0 if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if model and getattr(self.llm, "model", model) != model:
            logger.debug(
                "MemRL critic adapter reuses runner model %s instead of requested %s",
                getattr(self.llm, "model", None),
                model,
            )
        content = self.llm.generate(messages=messages, **kwargs) or ""
        return _CriticChatResponse(
            content=content,
            model=str(model or getattr(self.llm, "model", "")),
            usage={},
        )
