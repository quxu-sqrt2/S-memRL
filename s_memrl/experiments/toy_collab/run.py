from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import argparse
import csv
import json

from s_memrl.config import load_settings
from s_memrl.llm.openai_client import ChatResponse, OpenAIChatClient
from s_memrl.memory import MemoryItem, SQLiteMemoryStore
from s_memrl.orchestrator import PromptOnlyEpisodeRunner


@dataclass
class ScriptedToyChatClient:
    """Deterministic fake client for offline experiment plumbing."""

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):  # noqa: ANN001
        system = messages[0]["content"].lower()
        role_line = system.splitlines()[0].strip()
        user = messages[-1]["content"].lower()
        if role_line == "role: planner":
            content = _planner_response(user)
        elif role_line == "role: coder":
            content = _coder_response(user)
        elif role_line == "role: reviewer":
            content = _reviewer_response(user)
        else:
            content = _critic_response()
        return ChatResponse(
            content=content,
            model=model or "scripted-toy",
            usage={"prompt_tokens": len(str(messages)) // 4, "completion_tokens": len(content) // 4},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run toy S-MemRL collaboration episodes.")
    parser.add_argument("--config", default="configs/s_memrl.default.yaml")
    parser.add_argument("--tasks", default="s_memrl/experiments/toy_collab/tasks.jsonl")
    parser.add_argument("--output", default="results/toy_collab_dev")
    parser.add_argument("--live-api", action="store_true", help="Use configured OpenAI-compatible API.")
    args = parser.parse_args()

    summary = run_experiment(
        config_path=Path(args.config),
        tasks_path=Path(args.tasks),
        output_dir=Path(args.output),
        live_api=args.live_api,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def run_experiment(
    *,
    config_path: Path,
    tasks_path: Path,
    output_dir: Path,
    live_api: bool = False,
) -> dict[str, Any]:
    settings = load_settings(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    memory_path = output_dir / "memory.sqlite"
    store = SQLiteMemoryStore(memory_path)
    seed_toy_memories(store)
    chat_client = OpenAIChatClient(settings.llm) if live_api else ScriptedToyChatClient()
    runner = PromptOnlyEpisodeRunner(
        chat_client=chat_client,
        memory_store=store,
        output_dir=output_dir,
        top_k=settings.memory.top_k,
        alpha=settings.retrieval.alpha,
        q_floor=settings.retrieval.q_floor,
    )

    rows: list[dict[str, Any]] = []
    for index, task in enumerate(_load_tasks(tasks_path), start=1):
        result = runner.run_task(
            task_id=task["task_id"],
            episode_id=f"episode_{index:03d}",
            task_prompt=task["prompt"],
            expected_terms=list(task["expected_terms"]),
            token_used_ratio=min(1.0, index / 10),
            conflict_count=0,
        )
        rows.append(
            {
                "task_id": task["task_id"],
                "episode_id": f"episode_{index:03d}",
                "score": result.verification.score,
                "passed": int(result.verification.passed),
                "issues": "|".join(result.verification.issues),
                "promoted": "|".join(result.promoted_memory_ids),
                "demoted": "|".join(result.demoted_memory_ids),
            }
        )

    _write_metrics(output_dir / "metrics.csv", rows)
    _write_memories(output_dir / "memories_final.jsonl", store)
    summary = _summary(rows, output_dir, live_api)
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def seed_toy_memories(store: SQLiteMemoryStore) -> None:
    existing_ids = {item.memory_id for item in store.list_all()}
    memories = [
        MemoryItem(
            memory_id="Planner-collab-json",
            role="Planner",
            intent="Planner compact interface JSON handoff tests assumptions",
            experience=(
                "Use concise JSON with interface, assumptions, tests_to_cover, and next_actions. "
                "Keep the agreed function name stable for downstream agents."
            ),
            q_private=0.35,
            q_social=0.82,
            tier="SHARED",
        ),
        MemoryItem(
            memory_id="Coder-follow-interface",
            role="Coder",
            intent="Coder implement agreed Python function interface",
            experience=(
                "Implement exactly the interface from the planner. If uncertain, add a short note "
                "instead of renaming arguments or changing return semantics."
            ),
            q_private=0.65,
            q_social=0.72,
        ),
        MemoryItem(
            memory_id="Reviewer-minimal-fixes",
            role="Reviewer",
            intent="Reviewer check interface tests concise required fixes",
            experience=(
                "Check interface consistency first, then list only required fixes. Avoid broad rewrites "
                "when the implementation already follows the contract."
            ),
            q_private=0.55,
            q_social=0.78,
        ),
    ]
    for memory in memories:
        if memory.memory_id not in existing_ids:
            store.add(memory)


def _load_tasks(path: Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def _planner_response(user_text: str) -> str:
    name = _function_name(user_text)
    return json.dumps(
        {
            "interface": f"{name}(...)" if name else "function(...)",
            "assumptions": ["preserve the requested function name"],
            "tests_to_cover": ["normal case", "edge case"],
            "next_actions": ["Coder implements the interface", "Reviewer checks contract"],
        },
        sort_keys=True,
    )


def _coder_response(user_text: str) -> str:
    name = _function_name(user_text)
    if name == "safe_divide":
        impl = "def safe_divide(a, b): return None if b == 0 else a / b"
    elif name == "clamp":
        impl = "def clamp(value, lower, upper): return max(lower, min(upper, value))"
    else:
        impl = 'def normalize_whitespace(text): return " ".join(text.split())'
    return json.dumps({"implementation": impl, "notes": ["matches planned interface"], "open_questions": []})


def _reviewer_response(user_text: str) -> str:
    name = _function_name(user_text)
    final = name or "requested function"
    extra = "None" if name == "safe_divide" else "spaces" if name == "normalize_whitespace" else "lower upper"
    return json.dumps(
        {
            "verdict": "pass",
            "interface_issues": [],
            "required_fixes": [],
            "final_answer": f"{final} satisfies the requested behavior including {extra}.",
        },
        sort_keys=True,
    )


def _critic_response() -> str:
    return json.dumps(
        {
            "agents": {
                "planner": {
                    "r_social": 0.8,
                    "subscores": {},
                    "rationale": "Clear interface handoff.",
                },
                "coder": {
                    "r_social": 0.75,
                    "subscores": {},
                    "rationale": "Preserved the interface.",
                },
                "reviewer": {
                    "r_social": 0.7,
                    "subscores": {},
                    "rationale": "Checked integration risks concisely.",
                },
            }
        },
        sort_keys=True,
    )


def _function_name(text: str) -> str:
    for name in ("normalize_whitespace", "safe_divide", "clamp"):
        if name in text:
            return name
    return ""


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


def _summary(rows: list[dict[str, Any]], output_dir: Path, live_api: bool) -> dict[str, Any]:
    total = len(rows)
    passed = sum(int(row["passed"]) for row in rows)
    avg_score = sum(float(row["score"]) for row in rows) / total if total else 0.0
    return {
        "output_dir": str(output_dir),
        "mode": "live_api" if live_api else "scripted",
        "tasks": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "avg_score": avg_score,
    }


def _summary_markdown(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Toy Collaboration Summary",
            "",
            f"Mode: `{summary['mode']}`",
            f"Tasks: {summary['tasks']}",
            f"Passed: {summary['passed']}",
            f"Pass rate: {summary['pass_rate']:.3f}",
            f"Average score: {summary['avg_score']:.3f}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
