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

ROLE_RETRIEVAL_SPECS = {
    "planner": {
        "role": "Planner",
        "focus": "planning constraints, edge cases, task decomposition, and implementation risks",
    },
    "coder": {
        "role": "Coder",
        "focus": "implementation patterns, imports, APIs, data structures, and code pitfalls",
    },
    "reviewer": {
        "role": "Reviewer",
        "focus": "verification, hidden tests, exception behavior, and correction patterns",
    },
}


SOCIAL_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT
    + """

S-MemRL multi-agent protocol:
- Planner extracts constraints, edge cases, and implementation risks.
- Coder implements the complete solution using the Planner's plan.
- Reviewer checks the Coder's solution and gives actionable repair feedback.
- Coder Repair applies the Reviewer feedback and returns the final code.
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

Review the task, the Planner's notes, and the Coder's solution. Do not return a
full replacement solution. Give concise, actionable repair feedback for the Coder.
Focus on:
- signature/import/constant preservation
- hidden edge cases
- exact exception and return behavior
- likely test failures

Return concise bullets only. If the code appears correct, say "No repair needed"
and name the strongest evidence.
"""


CODER_REPAIR_PROMPT = """You are the Coder Repair agent in a multi-agent coding team.

Revise the Coder's solution using the Planner notes and Reviewer feedback. Preserve
the required code prefix, imports, constants, function name, parameters, return
type, and exception behavior.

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
        enable_role_retrieval: bool = True,
        enable_repair_loop: bool = True,
        **kwargs,
    ):
        self.enable_social_critic = bool(enable_social_critic)
        self.social_critic = social_critic
        self.critic_model = critic_model
        self.critic_temperature = float(critic_temperature)
        self.critic_max_tokens = int(critic_max_tokens)
        self.critic_max_retries = int(critic_max_retries)
        self.enable_role_retrieval = bool(enable_role_retrieval)
        self.enable_repair_loop = bool(enable_repair_loop)
        self._active_role_memory_contexts: Dict[str, str] = {}
        self._active_role_retrievals: Dict[str, Dict[str, Any]] = {}
        kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
        super().__init__(**kwargs)
        if self.enable_social_critic and self.social_critic is None:
            self.social_critic = self._build_default_social_critic()

    def _retrieve_memory_for_generation(self, prompt: str) -> Dict[str, Any]:
        self._active_role_memory_contexts = {}
        self._active_role_retrievals = {}
        if not self.enable_role_retrieval:
            return super()._retrieve_memory_for_generation(prompt)
        if self.mem is None or self.retrieve_k <= 0:
            return {
                "selected_ids": [],
                "retrieved_topk_queries": None,
                "memory_context": "",
                "retrieval_trace": {"mode": "role_retrieve_query", "roles": []},
            }

        selected_union: List[str] = []
        selected_seen: set[str] = set()
        combined_topk: Dict[str, float] = {}
        role_traces: List[Dict[str, Any]] = []
        combined_context_parts: List[str] = []
        simmax = 0.0
        threshold = self._get_retrieve_threshold()

        for agent_id, spec in ROLE_RETRIEVAL_SPECS.items():
            role = spec["role"]
            role_query = self._role_retrieval_query(prompt, role=role, focus=spec["focus"])
            selected_mems: List[Dict[str, Any]] = []
            role_topk = None
            role_simmax = 0.0
            try:
                try:
                    ret = self.mem.retrieve_query(
                        role_query,
                        k=self.retrieve_k,
                        threshold=threshold,
                        role=agent_id,
                    )
                except TypeError:
                    ret = self.mem.retrieve_query(role_query, k=self.retrieve_k, threshold=threshold)
                if isinstance(ret, tuple):
                    ret_result, role_topk = ret
                else:
                    ret_result, role_topk = ret, None
                selected_mems = (ret_result or {}).get("selected", []) if ret_result else []
                if not isinstance(selected_mems, list):
                    selected_mems = []
                role_simmax = float((ret_result or {}).get("simmax", 0.0) or 0.0)
            except Exception:
                logger.debug("S-MemRL role retrieval failed for %s", role, exc_info=True)

            role_ids = [
                str(m.get("memory_id") or m.get("id"))
                for m in selected_mems
                if isinstance(m, dict) and (m.get("memory_id") or m.get("id"))
            ]
            for mem_id in role_ids:
                if mem_id not in selected_seen:
                    selected_seen.add(mem_id)
                    selected_union.append(mem_id)

            if role_topk:
                for query, score in role_topk:
                    try:
                        score_value = float(score)
                    except Exception:
                        score_value = 0.0
                    combined_topk[str(query)] = max(combined_topk.get(str(query), -1.0), score_value)

            role_context = self._format_memory_context(selected_mems)
            if role_context:
                role_context = f"# Role-specific memory for {role}\n\n{role_context}"
                self._active_role_memory_contexts[agent_id] = role_context
                combined_context_parts.append(role_context)

            role_record = {
                "agent_id": agent_id,
                "role": role,
                "query_focus": spec["focus"],
                "selected_ids": role_ids,
                "retrieved_count": len(role_ids),
                "simmax": role_simmax,
                "visibility_scope": "private_plus_shared",
            }
            self._active_role_retrievals[agent_id] = role_record
            role_traces.append(role_record)
            simmax = max(simmax, role_simmax)

        return {
            "selected_ids": selected_union,
            "retrieved_topk_queries": sorted(
                combined_topk.items(), key=lambda item: item[1], reverse=True
            )
            if combined_topk
            else None,
            "memory_context": "\n\n".join(combined_context_parts),
            "retrieval_trace": {
                "mode": "role_retrieve_query",
                "retrieved_count": len(selected_union),
                "simmax": simmax,
                "roles": role_traces,
            },
        }

    def _generate_raw(self, prompt: str, *, memory_context: str = "") -> str:
        planner_output = self._call_role(
            role_system_prompt=PLANNER_PROMPT,
            user_content=prompt,
            memory_context=self._role_memory_context("planner", fallback=memory_context),
        )
        coder_output = self._call_role(
            role_system_prompt=CODER_PROMPT,
            user_content=self._compose_coder_input(prompt, planner_output),
            memory_context=self._role_memory_context("coder", fallback=memory_context),
        )
        reviewer_output = self._call_role(
            role_system_prompt=REVIEWER_PROMPT,
            user_content=self._compose_reviewer_input(prompt, planner_output, coder_output),
            memory_context=self._role_memory_context("reviewer", fallback=memory_context),
        )
        repair_output = ""
        if self.enable_repair_loop:
            repair_output = self._call_role(
                role_system_prompt=CODER_REPAIR_PROMPT,
                user_content=self._compose_repair_input(
                    prompt,
                    planner_output,
                    coder_output,
                    reviewer_output,
                ),
                memory_context=self._role_memory_context("coder", fallback=memory_context),
            )

        final_source = repair_output or reviewer_output or coder_output
        final_code = extract_code_from_response(final_source)
        if not final_code:
            logger.warning("S-MemRL rollout produced no extractable final code.")

        return self._compose_trace_response(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_output,
            repair_output=repair_output,
            role_retrievals=self._active_role_retrievals,
        )

    def _role_memory_context(self, agent_id: str, *, fallback: str) -> str:
        return self._active_role_memory_contexts.get(agent_id) or fallback

    @staticmethod
    def _role_retrieval_query(prompt: str, *, role: str, focus: str) -> str:
        return "\n\n".join(
            [
                prompt,
                "[S-MemRL ROLE RETRIEVAL]",
                f"Role: {role}",
                f"Retrieve memories useful for: {focus}.",
            ]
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
    def _compose_repair_input(
        prompt: str,
        planner_output: str,
        coder_output: str,
        reviewer_output: str,
    ) -> str:
        return "\n\n".join(
            [
                "[TASK]",
                prompt,
                "[PLANNER NOTES]",
                planner_output or "(empty)",
                "[ORIGINAL CODER SOLUTION]",
                coder_output or "(empty)",
                "[REVIEWER FEEDBACK]",
                reviewer_output or "(empty)",
            ]
        )

    @staticmethod
    def _compose_trace_response(
        *,
        final_code: str,
        planner_output: str,
        coder_output: str,
        reviewer_output: str,
        repair_output: str = "",
        role_retrievals: Dict[str, Dict[str, Any]] | None = None,
    ) -> str:
        # Keep the final code block first because the upstream BCB runner extracts
        # the first fenced code block from raw_response.
        trace = build_social_trace_payload(
            final_code=final_code,
            planner_output=planner_output,
            coder_output=coder_output,
            reviewer_output=reviewer_output,
            repair_output=repair_output,
            role_retrievals=role_retrievals,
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
                "[CODER REPAIR]",
                repair_output or "(empty)",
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
        role_memory_rewards = _role_memory_social_rewards(
            trace.get("role_retrieval", {}), social_rewards
        )
        if role_memory_rewards and hasattr(self.mem, "update_dual_q_values"):
            for mem_id, rewards in role_memory_rewards.items():
                if not rewards:
                    continue
                role_social = sum(rewards) / float(len(rewards))
                try:
                    dual_q_updates.update(
                        self.mem.update_dual_q_values(
                            retrieved_ids=[mem_id],
                            r_private=private_reward,
                            r_social=role_social,
                            source="s_memrl_social_bcb_role_task",
                        )
                    )
                except Exception:
                    logger.warning(
                        "S-MemRL role dual-Q update failed for %s", task_id, exc_info=True
                    )
                    record["warnings"].append("role dual-Q update failed")
        elif selected_ids and hasattr(self.mem, "update_dual_q_values"):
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
                "role_retrieval": trace.get("role_retrieval", {}),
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
                "role_retrieval": trace.get("role_retrieval", {}),
                "s_memrl_memory_schema": "s_memrl.memory_visibility.v1",
                "s_memrl_memory_tier": "shared",
                "s_memrl_owner_role": "global",
                "s_memrl_role_memories": _role_private_memories_from_trace(
                    task_id=task_id,
                    trace=trace,
                    social_rewards=social_rewards,
                    private_reward=private_reward,
                ),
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
            "enable_role_retrieval": self.enable_role_retrieval,
            "enable_repair_loop": self.enable_repair_loop,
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
                "role_retrieval": trace.get("role_retrieval", {}),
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
    repair_output: str = "",
    role_retrievals: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    role_retrievals = role_retrievals or {}
    return {
        "schema": SOCIAL_TRACE_SCHEMA,
        "final_code_present": bool((final_code or "").strip()),
        "role_retrieval": role_retrievals,
        "agents": [
            {
                "agent_id": "planner",
                "role": "Planner",
                "phase": "planning",
                "output": planner_output or "",
                "retrieval": role_retrievals.get("planner", {}),
            },
            {
                "agent_id": "coder",
                "role": "Coder",
                "phase": "implementation",
                "output": coder_output or "",
                "retrieval": role_retrievals.get("coder", {}),
            },
            {
                "agent_id": "reviewer",
                "role": "Reviewer",
                "phase": "review",
                "output": reviewer_output or "",
                "retrieval": role_retrievals.get("reviewer", {}),
            },
            {
                "agent_id": "coder_repair",
                "role": "Coder",
                "phase": "repair",
                "output": repair_output or "",
                "retrieval": role_retrievals.get("coder", {}),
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


def _role_memory_social_rewards(
    role_retrieval: Any,
    social_rewards: Dict[str, float],
) -> Dict[str, List[float]]:
    if not isinstance(role_retrieval, dict):
        return {}
    memory_rewards: Dict[str, List[float]] = {}
    for agent_id, retrieval in role_retrieval.items():
        if not isinstance(retrieval, dict):
            continue
        if agent_id not in social_rewards:
            continue
        selected_ids = retrieval.get("selected_ids", [])
        if not isinstance(selected_ids, list):
            continue
        for mem_id in selected_ids:
            if not mem_id:
                continue
            memory_rewards.setdefault(str(mem_id), []).append(float(social_rewards[agent_id]))
    return memory_rewards


def _role_private_memories_from_trace(
    *,
    task_id: str,
    trace: Dict[str, Any],
    social_rewards: Dict[str, float],
    private_reward: float,
) -> List[Dict[str, Any]]:
    agents = trace.get("agents", [])
    if not isinstance(agents, list):
        return []
    role_memories: List[Dict[str, Any]] = []
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        agent_id = str(agent.get("agent_id") or "").strip().lower()
        role = str(agent.get("role") or agent_id or "").strip()
        output = str(agent.get("output") or "").strip()
        if agent_id not in ROLE_RETRIEVAL_SPECS or not output:
            continue
        role_memories.append(
            {
                "agent_id": agent_id,
                "owner_role": agent_id,
                "role": role,
                "task_id": task_id,
                "phase": agent.get("phase"),
                "trajectory": "\n\n".join(
                    [
                        f"[S-MemRL ROLE PRIVATE MEMORY]",
                        f"Task: {task_id}",
                        f"Owner role: {role}",
                        f"Agent phase: {agent.get('phase')}",
                        f"Social reward: {float(social_rewards.get(agent_id, 0.0)):.4f}",
                        "",
                        "Role output:",
                        output,
                    ]
                ),
                "q_private": float(private_reward),
                "q_social": float(social_rewards.get(agent_id, 0.0)),
            }
        )
    return role_memories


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
