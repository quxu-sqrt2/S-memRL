from __future__ import annotations

from pathlib import Path

from s_memrl.experiments.toy_collab.run import run_experiment


def test_toy_collab_experiment_runs_scripted_mode(tmp_path: Path):
    summary = run_experiment(
        config_path=Path("configs/s_memrl.default.yaml"),
        tasks_path=Path("s_memrl/experiments/toy_collab/tasks.jsonl"),
        output_dir=tmp_path,
        live_api=False,
    )

    assert summary["tasks"] == 3
    assert summary["pass_rate"] == 1.0
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "memories_final.jsonl").exists()
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "trajectories" / "episode_001.jsonl").exists()

