"""
S-MemRL BigCodeBench runner.

This runner keeps the original MemRL BigCodeBench training/evaluation loop intact
and only replaces the single-agent code generation step with a lightweight
Planner -> Coder -> Reviewer rollout. Memory retrieval, official BigCodeBench
evaluation, Q updates, memory writing, train/val split, and checkpointing stay in
the upstream BCBRunner path for the first integration milestone.
"""

from __future__ import annotations

import logging
from typing import Dict, List

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.run.bcb_runner import BCBRunner, DEFAULT_SYSTEM_PROMPT


logger = logging.getLogger(__name__)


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

    def __init__(self, **kwargs):
        kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
        super().__init__(**kwargs)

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
        return "\n\n".join(
            [
                "```python\n" + final_code.strip() + "\n```",
                "[S-MEMRL MULTI-AGENT TRACE]",
                "[PLANNER]",
                planner_output or "(empty)",
                "[CODER]",
                coder_output or "(empty)",
                "[REVIEWER]",
                reviewer_output or "(empty)",
            ]
        ).strip()
