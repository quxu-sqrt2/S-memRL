from __future__ import annotations

from pathlib import Path
import pytest

from s_memrl.experiments.bigcodebench_mini.run import (
    extract_python_code,
    load_task_ids,
    load_tasks,
    resolve_task_ids,
    run_experiment_suite,
    run_experiment,
    verify_bigcodebench_code,
)


def test_extract_python_code_from_fenced_block():
    assert extract_python_code("```python\ndef task_func():\n    return 1\n```").startswith(
        "def task_func"
    )


def test_verify_bigcodebench_canonical_solution_for_fast_task():
    tasks = load_tasks(
        Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        ("BigCodeBench/1",),
    )
    task = tasks["BigCodeBench/1"]
    code = task["code_prompt"] + task["canonical_solution"]
    result = verify_bigcodebench_code(code=code, test_code=task["test"], timeout_seconds=8)
    assert result.passed


def test_load_task_ids_from_bigcodebench_prefix():
    ids = load_task_ids(
        Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        count=3,
        offset=1,
    )
    assert ids == ("BigCodeBench/1", "BigCodeBench/2", "BigCodeBench/3")


def test_resolve_task_ids_prefers_explicit_ids():
    ids = resolve_task_ids(
        data_path=Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        task_ids=("BigCodeBench/7",),
        task_count=None,
    )
    assert ids == ("BigCodeBench/7",)


def test_resolve_task_ids_rejects_explicit_ids_with_count():
    with pytest.raises(ValueError, match="task-count"):
        resolve_task_ids(
            data_path=Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
            task_ids=("BigCodeBench/7",),
            task_count=3,
        )


def test_load_task_ids_can_prescreen_canonical_solutions():
    ids = load_task_ids(
        Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        count=2,
        prescreen_canonical=True,
        prescreen_timeout_seconds=8,
    )
    assert len(ids) == 2
    assert all(task_id.startswith("BigCodeBench/") for task_id in ids)
    assert tuple(sorted(ids, key=lambda value: int(value.rsplit("/", 1)[1]))) == ids


def test_bigcodebench_mini_oracle_mode_runs(tmp_path: Path):
    summary = run_experiment(
        config_path=Path("configs/s_memrl.default.yaml"),
        data_path=Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        output_dir=tmp_path,
        task_ids=("BigCodeBench/1", "BigCodeBench/2"),
        variant="social_memory",
        live_api=False,
        timeout_seconds=8,
    )
    assert summary["tasks"] == 2
    assert summary["pass_rate"] == 1.0
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "selected_task_ids.json").exists()
    assert (tmp_path / "code_outputs" / "bcb_001.py").exists()
    assert (tmp_path / "trajectories" / "bcb_001.jsonl").exists()


def test_bigcodebench_mini_oracle_suite_runs_variants(tmp_path: Path):
    summary = run_experiment_suite(
        config_path=Path("configs/s_memrl.default.yaml"),
        data_path=Path("external/MemRL/data/bigcodebench/bigcodebench_full.jsonl"),
        output_dir=tmp_path,
        task_ids=("BigCodeBench/1",),
        variants=("no_memory", "private_only", "social_memory"),
        live_api=False,
        timeout_seconds=8,
    )
    assert [item["variant"] for item in summary["variants"]] == [
        "no_memory",
        "private_only",
        "social_memory",
    ]
    assert (tmp_path / "aggregate_metrics.csv").exists()
    assert (tmp_path / "selected_task_ids.json").exists()
    assert (tmp_path / "no_memory" / "metrics.csv").exists()
    assert (tmp_path / "private_only" / "metrics.csv").exists()
    assert (tmp_path / "social_memory" / "metrics.csv").exists()
