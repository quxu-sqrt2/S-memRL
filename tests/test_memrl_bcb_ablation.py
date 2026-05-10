from __future__ import annotations

import json
from pathlib import Path

from s_memrl.experiments.memrl_bcb_ablation.run import (
    categorize_failure,
    resolve_split_file,
    summarize_suite,
)


def test_resolve_split_file_writes_repeatable_train_ids(tmp_path: Path):
    data_path = tmp_path / "bcb.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps({"task_id": f"BigCodeBench/{idx}"})
            for idx in range(1, 6)
        ),
        encoding="utf-8",
    )

    split = resolve_split_file(
        output_dir=tmp_path / "out",
        data_path=data_path,
        explicit_split_file=None,
        task_ids=None,
        task_count=2,
        task_offset=1,
    )

    assert split.name == "bcb_2_offset_1.json"
    assert json.loads(split.read_text(encoding="utf-8")) == {
        "train_ids": ["BigCodeBench/2", "BigCodeBench/3"],
        "val_ids": [],
    }


def test_categorize_failure_uses_status_error_and_code():
    assert categorize_failure(status="PASS", error="", code="def task_func(): pass") == "pass"
    assert categorize_failure(status="FAIL", error="", code="") == "no_code"
    assert categorize_failure(status="TIMEOUT", error="", code="def task_func(): pass") == "timeout"
    assert (
        categorize_failure(status="SYNTAX_ERROR", error="invalid syntax", code="def bad")
        == "syntax_error"
    )
    assert (
        categorize_failure(
            status="RUNTIME_ERROR",
            error="Traceback...",
            code="def task_func(): raise RuntimeError()",
        )
        == "runtime_error"
    )
    assert (
        categorize_failure(
            status="FAIL",
            error="AssertionError: expected 1",
            code="def task_func(): return 2",
        )
        == "wrong_answer"
    )


def test_summarize_suite_reads_memrl_social_outputs(tmp_path: Path):
    run_dir = (
        tmp_path
        / "role_retrieval"
        / "bigcodebench_eval"
        / "instruct_full"
        / "social_memory"
        / "20260509_000000_gpt-5_social-rl-on"
    )
    train_dir = run_dir / "epoch1" / "train"
    train_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "output_dir": str(run_dir),
                "epochs": [
                    {
                        "epoch": 1,
                        "train": {
                            "total": 2,
                            "pass": 1,
                            "pass@1": 0.5,
                            "samples_path": str(train_dir / "samples.jsonl"),
                        },
                        "val": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (train_dir / "samples.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "BigCodeBench/1",
                        "status": "PASS",
                        "error": None,
                        "solution": "def task_func(): return 'ok'",
                    }
                ),
                json.dumps(
                    {
                        "task_id": "BigCodeBench/2",
                        "status": "TIMEOUT",
                        "error": "timeout",
                        "solution": "def task_func():\n    while True: pass",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    (train_dir / "social_credit.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "task_id": "BigCodeBench/1",
                        "eval_status": "PASS",
                        "selected_memory_ids": ["M1"],
                        "retrieval_trace": {"mode": "role_retrieve_query", "retrieved_count": 1},
                        "agents": [{"agent_id": "planner", "r_social": 0.8}],
                        "dual_q_updates": {"M1": {"q_private": 1.0, "q_social": 0.8}},
                    }
                ),
                json.dumps(
                    {
                        "task_id": "BigCodeBench/2",
                        "eval_status": "TIMEOUT",
                        "selected_memory_ids": [],
                        "retrieval_trace": {"mode": "role_retrieve_query", "retrieved_count": 0},
                        "agents": [{"agent_id": "planner", "r_social": -0.2}],
                        "dual_q_updates": {},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )

    summary = summarize_suite(tmp_path, variants=("role_retrieval",))

    assert summary["variants"][0]["final_pass_at_1"] == 0.5
    assert (tmp_path / "aggregate_metrics.csv").exists()
    task_failures = (tmp_path / "task_failures.csv").read_text(encoding="utf-8")
    assert "role_retrieve_query" in task_failures
    assert "timeout" in task_failures


def test_summarize_suite_records_failed_variant(tmp_path: Path):
    failed_dir = tmp_path / "no_memory"
    failed_dir.mkdir()
    (failed_dir / "variant_failure.json").write_text(
        json.dumps(
            {
                "variant": "no_memory",
                "return_code": 1,
                "runner_log": str(failed_dir / "runner.log"),
                "log_tail": "openai.APITimeoutError: Request timed out.",
            }
        ),
        encoding="utf-8",
    )

    summary = summarize_suite(tmp_path, variants=("no_memory",))

    assert summary["variants"][0]["epochs"] == 0
    assert "variant_failed" in summary["variants"][0]["final_failure_counts"]
    assert (tmp_path / "summary.md").exists()
