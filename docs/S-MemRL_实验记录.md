# S-MemRL Experiment Log

## 2026-05-08: WSL + GPT-5 BigCodeBench 50-task run

Environment:

- Runner: WSL Ubuntu-22.04, user `ykz`.
- Repository path: `/mnt/d/mywork/lwwgroup/S-MemRL`.
- Python environment: `uv` with `UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl`.
- Model endpoint: OpenAI-compatible API.
- Model: `gpt-5`.
- Variant: `social_memory`.

Verification:

```bash
uv run pytest
```

Result: `53 passed`.

Task selection:

```bash
uv run python -m s_memrl.experiments.bigcodebench_mini.run \
  --task-count 50 \
  --prescreen-canonical \
  --prescreen-timeout 8 \
  --variant social_memory \
  --output results/bigcodebench_50_oracle_prescreen
```

Oracle prescreen result: `50/50`, pass rate `1.000`.

Live GPT-5 smoke test:

```bash
S_MEMRL_CHAT_MODEL=gpt-5 \
uv run python -m s_memrl.experiments.bigcodebench_mini.run \
  --live-api \
  --task-count 1 \
  --prescreen-canonical \
  --prescreen-timeout 8 \
  --variant social_memory \
  --timeout 20 \
  --output results/bigcodebench_gpt5_smoke
```

Result: `1/1`, pass rate `1.000`.

Live GPT-5 50-task run with default `max_tokens=1200`:

```bash
S_MEMRL_CHAT_MODEL=gpt-5 \
uv run python -m s_memrl.experiments.bigcodebench_mini.run \
  --live-api \
  --task-count 50 \
  --prescreen-canonical \
  --prescreen-timeout 8 \
  --variant social_memory \
  --timeout 20 \
  --output results/bigcodebench_50_gpt5_social_memory
```

Result:

- Passed: `11/50`.
- Pass rate: `0.220`.
- Empty extracted code cases: `27/50`.

Diagnosis: many GPT-5 responses consumed the full visible completion budget (`token_out=1200`) and returned empty visible content. This made the result mostly a token-budget artifact rather than a reliable model or memory result.

Live GPT-5 50-task run with `S_MEMRL_MAX_TOKENS=8192`:

```bash
S_MEMRL_CHAT_MODEL=gpt-5 \
S_MEMRL_MAX_TOKENS=8192 \
S_MEMRL_CHAT_MAX_RETRIES=10 \
S_MEMRL_CHAT_RETRY_BACKOFF_SECONDS=1 \
uv run python -m s_memrl.experiments.bigcodebench_mini.run \
  --live-api \
  --task-count 50 \
  --prescreen-canonical \
  --prescreen-timeout 8 \
  --variant social_memory \
  --timeout 20 \
  --output results/bigcodebench_50_gpt5_social_memory_max8192
```

Result:

- Passed: `24/50`.
- Pass rate: `0.480`.
- Empty extracted code cases: `0/50`.
- Critic/update warnings: none.
- Verifier timeouts: none.

Result artifacts:

- `results/bigcodebench_50_gpt5_social_memory_max8192/summary.md`
- `results/bigcodebench_50_gpt5_social_memory_max8192/metrics.csv`
- `results/bigcodebench_50_gpt5_social_memory_max8192/selected_task_ids.json`
- `results/bigcodebench_50_gpt5_social_memory_max8192/episode_summaries.jsonl`
- `results/bigcodebench_50_gpt5_social_memory_max8192/memories_final.jsonl`

Interpretation:

- The WSL + uv setup is viable for real benchmark execution.
- GPT-5 needs a larger completion budget for this Chat Completions style workflow.
- The 50-task `social_memory` result is now a usable preliminary paper-experiment datapoint.
- The current memory seeds are too generic for difficult BigCodeBench tasks; after many failures, the seed memory Q values drop substantially, which suggests the next step should add either task-derived episodic memory creation or stronger reviewer repair prompts.

Immediate next steps:

- Run matching `no_memory` and `private_only` 50-task baselines with `S_MEMRL_MAX_TOKENS=8192`.
- Add per-task failure categorization from stderr and generated code.
- Add post-episode successful-solution memory creation, not only Q updates to static seed memories.
