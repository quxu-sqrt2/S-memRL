from __future__ import annotations

from pathlib import Path

from s_memrl.experiments.synthetic_retrieval.run import run_experiment


def test_synthetic_retrieval_experiment_writes_outputs(tmp_path: Path):
    summary = run_experiment(tmp_path, top_k=3)

    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "memories.jsonl").exists()
    assert (tmp_path / "cases.jsonl").exists()

    low = summary["s_memrl_low_lambda"]
    high = summary["s_memrl_high_lambda"]
    dynamic = summary["s_memrl_dynamic_lambda"]

    assert high["avg_topk_q_social"] > low["avg_topk_q_social"]
    assert dynamic["avg_social_lambda"] > low["avg_social_lambda"]
    assert high["role_leakage_rate"] == 0.0

