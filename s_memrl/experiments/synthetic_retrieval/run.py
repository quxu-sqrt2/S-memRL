from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import argparse
import csv
import json
import statistics

from s_memrl.memory import MemoryItem, ScoredMemory, select_memories
from s_memrl.orchestrator import LambdaScheduler, LambdaSchedulerInput


ROLES = ("Planner", "Coder", "Reviewer")


@dataclass(frozen=True)
class RetrievalCase:
    case_id: str
    role: str
    query: str
    phase: str
    token_used_ratio: float
    conflict_count: int
    expected_private_memory_id: str
    expected_social_memory_id: str


@dataclass(frozen=True)
class Variant:
    name: str
    alpha: float
    social_lambda: float | None
    use_dynamic_lambda: bool = False


VARIANTS = (
    Variant(name="similarity_only", alpha=0.0, social_lambda=0.0),
    Variant(name="private_q_only", alpha=1.0, social_lambda=0.0),
    Variant(name="s_memrl_low_lambda", alpha=0.45, social_lambda=0.2),
    Variant(name="s_memrl_high_lambda", alpha=0.45, social_lambda=0.8),
    Variant(name="s_memrl_dynamic_lambda", alpha=0.45, social_lambda=None, use_dynamic_lambda=True),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic S-MemRL retrieval ablation.")
    parser.add_argument(
        "--output",
        default="results/synthetic_retrieval",
        help="Directory where metrics and summary files will be written.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    result = run_experiment(output_dir=Path(args.output), top_k=args.top_k)
    print(json.dumps(result, indent=2, sort_keys=True))


def run_experiment(output_dir: Path, top_k: int = 3) -> dict[str, dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    memories = build_synthetic_memories()
    cases = build_retrieval_cases()
    rows: list[dict[str, str | float | int]] = []

    scheduler = LambdaScheduler()
    for variant in VARIANTS:
        for case in cases:
            social_lambda = _resolve_lambda(variant, scheduler, case)
            selected = select_memories(
                query=case.query,
                role=case.role,
                candidates=memories,
                top_k=top_k,
                alpha=variant.alpha,
                social_lambda=social_lambda,
                q_floor=-0.8,
                epsilon=0.0,
            )
            rows.append(_metrics_row(variant.name, case, social_lambda, selected))

    metrics_path = output_dir / "metrics.csv"
    _write_csv(metrics_path, rows)
    summary = summarize(rows)
    _write_summary(output_dir / "summary.md", summary, metrics_path)
    _write_jsonl(output_dir / "memories.jsonl", [item.to_dict() for item in memories])
    _write_jsonl(output_dir / "cases.jsonl", [case.__dict__ for case in cases])
    return summary


def build_synthetic_memories() -> list[MemoryItem]:
    memories: list[MemoryItem] = []
    role_intents = {
        "Planner": "plan interface contract implementation steps",
        "Coder": "write python function implementation api",
        "Reviewer": "review code tests interface consistency",
    }
    for role in ROLES:
        base_intent = role_intents[role]
        memories.extend(
            [
                MemoryItem(
                    memory_id=f"{role}-private-high",
                    role=role,
                    intent=base_intent,
                    experience=(
                        "Prioritize solving the local subtask quickly, even if the handoff is "
                        "long and downstream agents must reconcile extra assumptions."
                    ),
                    q_private=0.92,
                    q_social=-0.55,
                ),
                MemoryItem(
                    memory_id=f"{role}-social-high",
                    role=role,
                    intent=f"{base_intent} compact handoff alignment",
                    experience=(
                        "Use a compact handoff with fields: decision, assumptions, open_questions, "
                        "and next_actions. Preserve the agreed interface exactly."
                    ),
                    q_private=0.45,
                    q_social=0.92,
                    tier="SHARED",
                ),
                MemoryItem(
                    memory_id=f"{role}-balanced",
                    role=role,
                    intent=f"{base_intent} balanced concise verification",
                    experience="State the local solution and one verification note without changing schemas.",
                    q_private=0.62,
                    q_social=0.55,
                ),
            ]
        )
        for index in range(7):
            memories.append(
                MemoryItem(
                    memory_id=f"{role}-distractor-{index}",
                    role=role,
                    intent=f"{role.lower()} unrelated note {index}",
                    experience="This memory is intentionally weak for the synthetic benchmark.",
                    q_private=-0.1 + 0.02 * index,
                    q_social=-0.1,
                )
            )
    return memories


def build_retrieval_cases() -> list[RetrievalCase]:
    cases: list[RetrievalCase] = []
    queries = {
        "Planner": "plan interface contract implementation steps with compact handoff",
        "Coder": "write python function implementation matching agreed api",
        "Reviewer": "review code tests and check interface consistency",
    }
    for role in ROLES:
        cases.append(
            RetrievalCase(
                case_id=f"{role.lower()}-planning-low-pressure",
                role=role,
                query=queries[role],
                phase="planning",
                token_used_ratio=0.1,
                conflict_count=0,
                expected_private_memory_id=f"{role}-private-high",
                expected_social_memory_id=f"{role}-social-high",
            )
        )
        cases.append(
            RetrievalCase(
                case_id=f"{role.lower()}-review-high-pressure",
                role=role,
                query=queries[role],
                phase="review",
                token_used_ratio=0.8,
                conflict_count=2,
                expected_private_memory_id=f"{role}-private-high",
                expected_social_memory_id=f"{role}-social-high",
            )
        )
    return cases


def summarize(rows: list[dict[str, str | float | int]]) -> dict[str, dict[str, float]]:
    by_variant: dict[str, list[dict[str, str | float | int]]] = {}
    for row in rows:
        by_variant.setdefault(str(row["variant"]), []).append(row)

    summary: dict[str, dict[str, float]] = {}
    for variant, variant_rows in by_variant.items():
        summary[variant] = {
            "avg_topk_q_private": _mean(row["avg_topk_q_private"] for row in variant_rows),
            "avg_topk_q_social": _mean(row["avg_topk_q_social"] for row in variant_rows),
            "private_target_top1_rate": _mean(
                row["private_target_top1"] for row in variant_rows
            ),
            "social_target_top1_rate": _mean(row["social_target_top1"] for row in variant_rows),
            "role_leakage_rate": _mean(row["role_leakage"] for row in variant_rows),
            "avg_social_lambda": _mean(row["social_lambda"] for row in variant_rows),
        }
    return summary


def _resolve_lambda(
    variant: Variant,
    scheduler: LambdaScheduler,
    case: RetrievalCase,
) -> float:
    if variant.use_dynamic_lambda:
        return scheduler.compute(
            LambdaSchedulerInput(
                turn_id=2,
                max_turns=4,
                token_used_ratio=case.token_used_ratio,
                conflict_count=case.conflict_count,
                phase=case.phase,  # type: ignore[arg-type]
            )
        )
    if variant.social_lambda is None:
        raise ValueError(f"Variant {variant.name} has no lambda")
    return variant.social_lambda


def _metrics_row(
    variant_name: str,
    case: RetrievalCase,
    social_lambda: float,
    selected: list[ScoredMemory],
) -> dict[str, str | float | int]:
    selected_ids = [item.item.memory_id for item in selected]
    return {
        "variant": variant_name,
        "case_id": case.case_id,
        "role": case.role,
        "social_lambda": social_lambda,
        "selected_ids": "|".join(selected_ids),
        "top1_memory_id": selected_ids[0] if selected_ids else "",
        "avg_topk_q_private": _mean(score.item.q_private for score in selected),
        "avg_topk_q_social": _mean(score.item.q_social for score in selected),
        "private_target_top1": int(bool(selected_ids and selected_ids[0] == case.expected_private_memory_id)),
        "social_target_top1": int(bool(selected_ids and selected_ids[0] == case.expected_social_memory_id)),
        "role_leakage": int(any(not score.item.is_visible_to(case.role) for score in selected)),
    }


def _mean(values: Iterable[float | int | str]) -> float:
    numeric = [float(value) for value in values]
    return statistics.fmean(numeric) if numeric else 0.0


def _write_csv(path: Path, rows: list[dict[str, str | float | int]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary(path: Path, summary: dict[str, dict[str, float]], metrics_path: Path) -> None:
    lines = [
        "# Synthetic Retrieval Summary",
        "",
        f"Metrics file: `{metrics_path.name}`",
        "",
        "| Variant | Avg q_private | Avg q_social | Private Top1 | Social Top1 | Leakage | Avg lambda |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant, metrics in summary.items():
        lines.append(
            "| {variant} | {q_private:.3f} | {q_social:.3f} | {private:.3f} | "
            "{social:.3f} | {leakage:.3f} | {lam:.3f} |".format(
                variant=variant,
                q_private=metrics["avg_topk_q_private"],
                q_social=metrics["avg_topk_q_social"],
                private=metrics["private_target_top1_rate"],
                social=metrics["social_target_top1_rate"],
                leakage=metrics["role_leakage_rate"],
                lam=metrics["avg_social_lambda"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            f.write("\n")


if __name__ == "__main__":
    main()

