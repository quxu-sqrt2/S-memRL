from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import re

from s_memrl.config import load_settings
from s_memrl.credit import LLMMCACritic
from s_memrl.llm.openai_client import ChatResponse, OpenAIChatClient
from s_memrl.memory import MemoryItem, SQLiteMemoryStore, apply_credit_updates
from s_memrl.orchestrator import (
    AgentRole,
    AgentStep,
    EpisodeTrajectory,
    LambdaScheduler,
    LambdaSchedulerInput,
    PromptAgent,
)
from s_memrl.utils import append_jsonl


DEFAULT_TASK_IDS = ("BigCodeBench/1", "BigCodeBench/2", "BigCodeBench/3")
ExperimentVariant = Literal["no_memory", "private_only", "social_memory"]
EXPERIMENT_VARIANTS: tuple[ExperimentVariant, ...] = (
    "no_memory",
    "private_only",
    "social_memory",
)


BCB_ROLES: tuple[AgentRole, ...] = (
    AgentRole(
        agent_id="planner",
        role="Planner",
        contract=(
            "You inspect the benchmark task and produce a compact implementation plan. "
            "Do not write final code. Preserve the required function signature exactly."
        ),
        output_contract=(
            "Return concise JSON with keys: signature, required_behavior, edge_cases, next_actions."
        ),
    ),
    AgentRole(
        agent_id="coder",
        role="Coder",
        contract=(
            "You write the full Python solution for the benchmark task. Preserve imports, "
            "function name, parameters, and return behavior from the prompt."
        ),
        output_contract=(
            "Return exactly one fenced ```python code block containing complete self-contained code. "
            "Do not include prose outside the code block."
        ),
    ),
    AgentRole(
        agent_id="reviewer",
        role="Reviewer",
        contract=(
            "You review the coder solution against the benchmark prompt and tests. If it is correct, "
            "repeat the complete code unchanged. If not, return a corrected complete solution."
        ),
        output_contract=(
            "Return exactly one fenced ```python code block containing the final complete code. "
            "Do not include prose outside the code block."
        ),
    ),
)


@dataclass(frozen=True)
class CodeVerificationResult:
    score: float
    passed: bool
    stdout: str
    stderr: str
    timeout: bool = False


@dataclass
class OracleBigCodeBenchClient:
    tasks_by_id: dict[str, dict[str, Any]]

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):  # noqa: ANN001
        system = messages[0]["content"].lower()
        user = messages[-1]["content"]
        if system.splitlines()[0].strip() == "role: planner":
            task_id = _task_id_from_text(user)
            task = self.tasks_by_id[task_id]
            content = json.dumps(
                {
                    "signature": task["code_prompt"].strip().splitlines()[-1],
                    "required_behavior": task["instruct_prompt"][:600],
                    "edge_cases": ["see benchmark tests"],
                    "next_actions": ["Coder writes complete code", "Reviewer returns final code"],
                },
                sort_keys=True,
            )
        elif system.splitlines()[0].strip() in {"role: coder", "role: reviewer"}:
            task_id = _task_id_from_text(user)
            task = self.tasks_by_id[task_id]
            content = "```python\n" + task["code_prompt"] + task["canonical_solution"] + "\n```"
        else:
            content = json.dumps(
                {
                    "agents": {
                        "planner": {"r_social": 0.75, "subscores": {}, "rationale": "clear plan"},
                        "coder": {"r_social": 0.8, "subscores": {}, "rationale": "valid code"},
                        "reviewer": {"r_social": 0.7, "subscores": {}, "rationale": "finalized code"},
                    }
                },
                sort_keys=True,
            )
        return ChatResponse(
            content=content,
            model=model or "oracle-bcb",
            usage={"prompt_tokens": len(str(messages)) // 4, "completion_tokens": len(content) // 4},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small BigCodeBench collaboration benchmark.")
    parser.add_argument("--config", default="configs/s_memrl.default.yaml")
    parser.add_argument(
        "--data",
        default="external/MemRL/data/bigcodebench/bigcodebench_full.jsonl",
    )
    parser.add_argument("--output", default="results/bigcodebench_mini_dev")
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument(
        "--task-count",
        type=int,
        default=None,
        help="Use the first N tasks from the BigCodeBench data file when task ids are not provided.",
    )
    parser.add_argument(
        "--task-offset",
        type=int,
        default=0,
        help="Skip this many tasks before applying --task-count.",
    )
    parser.add_argument(
        "--prescreen-canonical",
        action="store_true",
        help="Only auto-select tasks whose canonical solution passes local verification.",
    )
    parser.add_argument(
        "--prescreen-timeout",
        type=int,
        default=8,
        help="Per-task timeout used while prescreening canonical solutions.",
    )
    parser.add_argument("--variant", choices=EXPERIMENT_VARIANTS, default="social_memory")
    parser.add_argument(
        "--variants",
        nargs="*",
        choices=EXPERIMENT_VARIANTS,
        help="Run multiple variants and write aggregate results under the output directory.",
    )
    parser.add_argument("--live-api", action="store_true")
    parser.add_argument("--timeout", type=int, default=12)
    args = parser.parse_args()
    task_ids = resolve_task_ids(
        data_path=Path(args.data),
        task_ids=tuple(args.task_ids) if args.task_ids else None,
        task_count=args.task_count,
        task_offset=args.task_offset,
        prescreen_canonical=args.prescreen_canonical,
        prescreen_timeout_seconds=args.prescreen_timeout,
    )

    if args.variants:
        summary = run_experiment_suite(
            config_path=Path(args.config),
            data_path=Path(args.data),
            output_dir=Path(args.output),
            task_ids=task_ids,
            variants=tuple(args.variants),
            live_api=args.live_api,
            timeout_seconds=args.timeout,
        )
    else:
        summary = run_experiment(
            config_path=Path(args.config),
            data_path=Path(args.data),
            output_dir=Path(args.output),
            task_ids=task_ids,
            variant=args.variant,
            live_api=args.live_api,
            timeout_seconds=args.timeout,
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


def run_experiment_suite(
    *,
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    task_ids: tuple[str, ...] = DEFAULT_TASK_IDS,
    variants: tuple[ExperimentVariant, ...] = EXPERIMENT_VARIANTS,
    live_api: bool = False,
    timeout_seconds: int = 12,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in variants:
        variant_summary = run_experiment(
            config_path=config_path,
            data_path=data_path,
            output_dir=output_dir / variant,
            task_ids=task_ids,
            variant=variant,
            live_api=live_api,
            timeout_seconds=timeout_seconds,
        )
        summaries.append(variant_summary)
    _write_suite_metrics(output_dir / "aggregate_metrics.csv", summaries)
    (output_dir / "selected_task_ids.json").write_text(
        json.dumps(list(task_ids), indent=2),
        encoding="utf-8",
    )
    suite_summary = {
        "mode": "live_api" if live_api else "oracle",
        "output_dir": str(output_dir),
        "selected_task_ids": list(task_ids),
        "variants": summaries,
    }
    (output_dir / "summary.md").write_text(_suite_summary_markdown(suite_summary), encoding="utf-8")
    return suite_summary


def run_experiment(
    *,
    config_path: Path,
    data_path: Path,
    output_dir: Path,
    task_ids: tuple[str, ...] = DEFAULT_TASK_IDS,
    variant: ExperimentVariant = "social_memory",
    live_api: bool = False,
    timeout_seconds: int = 12,
) -> dict[str, Any]:
    settings = load_settings(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "selected_task_ids.json").write_text(
        json.dumps(list(task_ids), indent=2),
        encoding="utf-8",
    )
    tasks_by_id = load_tasks(data_path, task_ids)
    store = SQLiteMemoryStore(output_dir / "memory.sqlite")
    configure_bcb_memories(store, variant)
    chat_client = OpenAIChatClient(settings.llm) if live_api else OracleBigCodeBenchClient(tasks_by_id)
    critic = LLMMCACritic(chat_client, model=settings.critic.model, temperature=settings.critic.temperature)
    scheduler = LambdaScheduler()
    top_k = 0 if variant == "no_memory" else settings.memory.top_k
    alpha = 0.0 if variant == "no_memory" else settings.retrieval.alpha

    rows: list[dict[str, Any]] = []
    for index, task_id in enumerate(task_ids, start=1):
        task = tasks_by_id[task_id]
        episode_id = f"bcb_{index:03d}"
        trajectory, retrieval_records = run_bcb_episode(
            task=task,
            episode_id=episode_id,
            chat_client=chat_client,
            store=store,
            scheduler=scheduler,
            top_k=top_k,
            alpha=alpha,
            q_floor=settings.retrieval.q_floor,
            variant=variant,
            output_dir=output_dir,
        )
        final_code = extract_final_code(trajectory)
        verification = verify_bigcodebench_code(
            code=final_code,
            test_code=task["test"],
            timeout_seconds=timeout_seconds,
        )
        critic_result = critic.evaluate(
            {
                "task_id": task_id,
                "episode_id": episode_id,
                "global_reward": verification.score,
                "verification": {
                    "passed": verification.passed,
                    "timeout": verification.timeout,
                    "stderr_tail": verification.stderr[-1200:],
                },
                "agents": [{"agent_id": role.agent_id, "role": role.role} for role in BCB_ROLES],
                "trajectory": trajectory.compact_transcript(max_chars_per_step=2400),
            },
            [role.agent_id for role in BCB_ROLES],
        )
        update_result = apply_credit_updates(
            store=store,
            retrieval_records=retrieval_records,
            critic_result=critic_result,
            private_rewards={role.agent_id: verification.score for role in BCB_ROLES},
            promote_social_threshold=2.0 if variant != "social_memory" else 0.75,
            demote_social_threshold=-2.0 if variant != "social_memory" else -0.4,
        )
        code_path = output_dir / "code_outputs" / f"{episode_id}.py"
        code_path.parent.mkdir(parents=True, exist_ok=True)
        code_path.write_text(final_code, encoding="utf-8")
        row = {
            "variant": variant,
            "task_id": task_id,
            "episode_id": episode_id,
            "passed": int(verification.passed),
            "score": verification.score,
            "timeout": int(verification.timeout),
            "promoted": "|".join(item.memory_id for item in update_result.promoted),
            "demoted": "|".join(item.memory_id for item in update_result.demoted),
            "critic_warnings": "|".join(critic_result.warnings),
            "update_warnings": "|".join(update_result.warnings),
            "stderr_tail": verification.stderr[-300:].replace("\n", "\\n"),
        }
        rows.append(row)
        append_jsonl(output_dir / "episode_summaries.jsonl", row)

    _write_metrics(output_dir / "metrics.csv", rows)
    _write_memories(output_dir / "memories_final.jsonl", store)
    summary = _summary(rows, output_dir, live_api, variant)
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def run_bcb_episode(
    *,
    task: dict[str, Any],
    episode_id: str,
    chat_client,
    store: SQLiteMemoryStore,
    scheduler: LambdaScheduler,
    top_k: int,
    alpha: float,
    q_floor: float | None,
    variant: ExperimentVariant,
    output_dir: Path,
) -> tuple[EpisodeTrajectory, list]:
    task_id = task["task_id"]
    task_prompt = _task_prompt(task)
    shared_context = ""
    trajectory = EpisodeTrajectory(task_id=task_id, episode_id=episode_id)
    retrieval_records = []
    for turn_id, role in enumerate(BCB_ROLES, start=1):
        social_lambda = scheduler.compute(
            LambdaSchedulerInput(
                turn_id=turn_id,
                max_turns=len(BCB_ROLES),
                token_used_ratio=min(1.0, turn_id / 4),
                conflict_count=0,
                phase="review" if role.role == "Reviewer" else "implementation" if role.role == "Coder" else "planning",
            )
        )
        if variant != "social_memory":
            social_lambda = 0.0
        agent = PromptAgent(
            role=role,
            chat_client=chat_client,
            memory_store=store,
            top_k=top_k,
            alpha=alpha,
            q_floor=q_floor,
            model=None,
            temperature=0.1,
        )
        result = agent.run(
            task_id=task_id,
            episode_id=episode_id,
            turn_id=turn_id,
            task_prompt=task_prompt,
            shared_context=shared_context,
            social_lambda=social_lambda,
        )
        trajectory.append(result.step)
        retrieval_records.append(result.retrieval)
        shared_context = f"{shared_context}\n\n{role.role} output:\n{result.step.output_text}".strip()
        append_jsonl(output_dir / "retrieval_logs.jsonl", result.retrieval.to_dict())
    trajectory_path = output_dir / "trajectories" / f"{episode_id}.jsonl"
    for step in trajectory.steps:
        append_jsonl(trajectory_path, step.to_dict())
    return trajectory, retrieval_records


def verify_bigcodebench_code(
    *,
    code: str,
    test_code: str,
    timeout_seconds: int = 12,
) -> CodeVerificationResult:
    if not code.strip():
        return CodeVerificationResult(score=0.0, passed=False, stdout="", stderr="No code extracted")
    script = f"{code}\n\n{test_code}\n\nif __name__ == '__main__':\n    unittest.main()\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test_solution.py"
        path.write_text(script, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return CodeVerificationResult(
                score=0.0,
                passed=False,
                stdout=_coerce_process_text(exc.stdout),
                stderr=_coerce_process_text(exc.stderr) + "\nTIMEOUT",
                timeout=True,
            )
    passed = completed.returncode == 0
    return CodeVerificationResult(
        score=1.0 if passed else 0.0,
        passed=passed,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _coerce_process_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def extract_final_code(trajectory: EpisodeTrajectory) -> str:
    for step in reversed(trajectory.steps):
        code = extract_python_code(step.output_text)
        if code:
            return code
    return ""


def extract_python_code(text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()
    if "def task_func" in text:
        return text.strip()
    return ""


def load_tasks(path: Path, task_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    wanted = set(task_ids)
    found: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["task_id"] in wanted:
                found[row["task_id"]] = row
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"Missing BigCodeBench tasks: {sorted(missing)}")
    return found


def resolve_task_ids(
    *,
    data_path: Path,
    task_ids: tuple[str, ...] | None = None,
    task_count: int | None = None,
    task_offset: int = 0,
    prescreen_canonical: bool = False,
    prescreen_timeout_seconds: int = 8,
) -> tuple[str, ...]:
    if task_ids:
        if task_count is not None:
            raise ValueError("--task-count cannot be combined with explicit --task-ids")
        return task_ids
    if task_count is None:
        return DEFAULT_TASK_IDS
    return load_task_ids(
        data_path,
        count=task_count,
        offset=task_offset,
        prescreen_canonical=prescreen_canonical,
        prescreen_timeout_seconds=prescreen_timeout_seconds,
    )


def load_task_ids(
    path: Path,
    *,
    count: int,
    offset: int = 0,
    prescreen_canonical: bool = False,
    prescreen_timeout_seconds: int = 8,
) -> tuple[str, ...]:
    if count <= 0:
        raise ValueError("count must be positive")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    selected: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index < offset:
                continue
            row = json.loads(line)
            if prescreen_canonical:
                canonical_code = row["code_prompt"] + row["canonical_solution"]
                verification = verify_bigcodebench_code(
                    code=canonical_code,
                    test_code=row["test"],
                    timeout_seconds=prescreen_timeout_seconds,
                )
                if not verification.passed:
                    continue
            selected.append(row["task_id"])
            if len(selected) >= count:
                break
    if len(selected) < count:
        raise ValueError(f"Requested {count} task ids, but only found {len(selected)}")
    return tuple(selected)


def configure_bcb_memories(store: SQLiteMemoryStore, variant: ExperimentVariant) -> None:
    if variant == "no_memory":
        return
    seed_bcb_memories(store, shared_planner_memory=variant == "social_memory")


def seed_bcb_memories(store: SQLiteMemoryStore, *, shared_planner_memory: bool = True) -> None:
    existing = {item.memory_id for item in store.list_all()}
    memories = [
        MemoryItem(
            memory_id="BCB-planner-signature",
            role="Planner",
            intent="BigCodeBench preserve function signature imports tests edge cases",
            experience=(
                "Extract the required function signature and constraints first. Keep the benchmark's "
                "function name and parameters unchanged for Coder and Reviewer."
            ),
            q_private=0.45,
            q_social=0.82,
            tier="SHARED" if shared_planner_memory else "PRIVATE",
        ),
        MemoryItem(
            memory_id="BCB-coder-complete-code",
            role="Coder",
            intent="BigCodeBench write complete self contained python code",
            experience=(
                "Return one complete Python code block including the provided imports and function "
                "definition. Do not include prose outside the code block."
            ),
            q_private=0.65,
            q_social=0.72,
        ),
        MemoryItem(
            memory_id="BCB-reviewer-final-code",
            role="Reviewer",
            intent="BigCodeBench review final code preserve tests",
            experience=(
                "Return the final complete code block. If the coder solution matches the prompt, repeat "
                "it unchanged instead of introducing style-only edits."
            ),
            q_private=0.58,
            q_social=0.78,
        ),
    ]
    for memory in memories:
        if memory.memory_id not in existing:
            store.add(memory)


def _task_prompt(task: dict[str, Any]) -> str:
    return "\n\n".join(
        [
            f"Benchmark task_id: {task['task_id']}",
            "Instruction:",
            task["instruct_prompt"],
            "Required code prefix:",
            "```python\n" + task["code_prompt"] + "```",
        ]
    )


def _task_id_from_text(text: str) -> str:
    match = re.search(r"Benchmark task_id:\s*(BigCodeBench/\d+)", text)
    if not match:
        raise ValueError("Could not identify BigCodeBench task id in prompt")
    return match.group(1)


def _write_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_memories(path: Path, store: SQLiteMemoryStore) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in store.export_jsonl_records():
            f.write(json.dumps(item, ensure_ascii=False, sort_keys=True))
            f.write("\n")


def _write_suite_metrics(path: Path, summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "mode", "tasks", "passed", "pass_rate", "output_dir"],
        )
        writer.writeheader()
        writer.writerows(
            {
                "variant": summary["variant"],
                "mode": summary["mode"],
                "tasks": summary["tasks"],
                "passed": summary["passed"],
                "pass_rate": summary["pass_rate"],
                "output_dir": summary["output_dir"],
            }
            for summary in summaries
        )


def _summary(
    rows: list[dict[str, Any]],
    output_dir: Path,
    live_api: bool,
    variant: ExperimentVariant,
) -> dict[str, Any]:
    total = len(rows)
    passed = sum(int(row["passed"]) for row in rows)
    return {
        "output_dir": str(output_dir),
        "mode": "live_api" if live_api else "oracle",
        "variant": variant,
        "tasks": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# BigCodeBench Mini Summary",
            "",
            f"Mode: `{summary['mode']}`",
            f"Variant: `{summary['variant']}`",
            f"Tasks: {summary['tasks']}",
            f"Passed: {summary['passed']}",
            f"Pass rate: {summary['pass_rate']:.3f}",
            "",
        ]
    )


def _suite_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# BigCodeBench Mini Ablation Summary",
        "",
        f"Mode: `{summary['mode']}`",
        "",
        "| Variant | Tasks | Passed | Pass rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant_summary in summary["variants"]:
        lines.append(
            "| {variant} | {tasks} | {passed} | {pass_rate:.3f} |".format(
                variant=variant_summary["variant"],
                tasks=variant_summary["tasks"],
                passed=variant_summary["passed"],
                pass_rate=variant_summary["pass_rate"],
            )
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
