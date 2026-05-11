# S-MemRL Experiment Log

## 2026-05-09: BigCodeBench eval dependency fix

Issue:

- The interrupted 20-task run exposed several environment-induced false
  failures:
  - `BigCodeBench/9`: `No module named 'matplotlib'`
  - `BigCodeBench/17`: `No module named 'psutil'`
  - `BigCodeBench/20`: `No module named 'seaborn'`

Fix:

- Added the observed missing eval dependencies to the project `memrl` extra:
  `matplotlib`, `psutil`, and `seaborn`.
- Synced the WSL environment with:

```bash
UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl \
uv sync --extra dev --extra memrl
```

Verification:

- Canonical BigCodeBench solutions now pass for `BigCodeBench/9`,
  `BigCodeBench/17`, and `BigCodeBench/20` in the WSL environment.

Interpretation:

- The previous 20-task `no_memory` and partial `shared_retrieval` results should
  be treated as environment-contaminated smoke data, not paper-facing numbers.
- Future 20-task reruns should use the updated WSL environment before comparing
  memory variants.

## Current MemRL BCB Ablation Meaning

The current scripted variants mean:

- `no_memory`: multi-agent Planner/Coder/Reviewer rollout inside the MemRL BCB
  runner, with memory writing still occurring after each epoch, but no memory is
  retrieved into prompts because `retrieve_k=0`.
- `shared_retrieval`: one task-level retrieval query is issued before the
  multi-agent rollout. The same retrieved memory context is injected into all
  roles. Retrieved memories receive task-level private reward and average
  social credit.
- `role_retrieval`: Planner, Coder, and Reviewer each issue a role-specific
  retrieval query. Each role receives its own retrieved memory context.
  Retrieved memories receive role-attributed social credit based on the roles
  that selected them.

Important nuance:

- `shared_retrieval` is currently a shared prompt context over the same global
  MemRL memory store.
- `role_retrieval` is not yet three physically separate long-term memory pools.
  It is role-specific query/context/credit attribution over the same underlying
  memory store.
- Private/shared role-scoped memory visibility and promotion rules remain a
  future S-MemRL mechanism.

Paper-facing hypothesis:

- The baseline claim is not simply "more memory is better." The useful claim is
  that social/multi-agent memory should improve when retrieval and credit
  assignment match collaboration structure.
- `shared_retrieval` tests whether generic runtime memory helps the whole team.
- `role_retrieval` tests whether role-conditioned memory access and role-level
  social credit assignment provide cleaner transfer for Planner/Coder/Reviewer
  collaboration.
- A stronger future variant will add actual role-private/shared memory
  visibility. That would turn the current role-conditioned retrieval into a
  fuller S-MemRL memory architecture.

## 2026-05-09: Vendored MemRL 5-task scripted ablation retry

Purpose:

- Retry the scripted vendored MemRL ablation after transient `401
  invalid_api_key` responses from the OpenAI-compatible endpoint.
- Verify that the new suite runner can execute all three variants and produce
  aggregate/failure tables automatically.

Environment:

- Runner: WSL Ubuntu-22.04, user `ykz`.
- Repository path: `/mnt/d/mywork/lwwgroup/S-MemRL`.
- Python environment: `uv` with `UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl`.
- Model endpoint: OpenAI-compatible API.
- Model: `gpt-5`.
- Output root: `/home/ykz/smemrl-results/memrl_bcb_ablation_5task_retry_20260509`.
- Tasks: `BigCodeBench/1` through `BigCodeBench/5`.
- Epochs: `2`.
- Completion budget: `8192`.

Command:

```bash
uv run python -m s_memrl.experiments.memrl_bcb_ablation.run \
  --output /home/ykz/smemrl-results/memrl_bcb_ablation_5task_retry_20260509 \
  --task-count 5 \
  --task-offset 1 \
  --epochs 2 \
  --max-tokens 8192 \
  --critic-max-tokens 4096 \
  --eval-timeout 20 \
  --untrusted-hard-timeout 40
```

Result:

| Variant | Epoch 2 pass@1 | Epoch 2 pass | Final failure counts |
| --- | ---: | ---: | --- |
| `no_memory` | `0.80` | `4/5` | `{"pass": 4, "wrong_answer": 1}` |
| `shared_retrieval` | `1.00` | `5/5` | `{"pass": 5}` |
| `role_retrieval` | `1.00` | `5/5` | `{"pass": 5}` |

Artifacts:

- `summary.md`
- `summary.json`
- `aggregate_metrics.csv`
- `task_failures.csv`
- Per-variant MemRL run directories under each variant output directory.

Interpretation:

- The `401` issue was not caused by missing environment variables in the
  runner command; retrying with the same key and model completed successfully.
- The scripted suite now provides a repeatable small ablation table and
  per-task failure categories.
- On this 5-task smoke set, both memory-enabled variants reached `5/5` by
  epoch 2, while `no_memory` missed `BigCodeBench/5`.
- This is still a smoke-scale result. The next paper-facing step is a 10-20 task
  run with the same script and a fixed task split.

## 2026-05-08: Vendored MemRL social BCB ablation sanity

Purpose:

- Verify that the MemRL-integrated S-MemRL runner can execute several
  comparable settings end to end in WSL.
- Confirm that epoch 2 can retrieve memories written after epoch 1.
- Confirm that shared retrieval and role-specific retrieval produce distinct
  dual-Q update sources.

Environment:

- Runner: WSL Ubuntu-22.04, user `ykz`.
- Repository path: `/mnt/d/mywork/lwwgroup/S-MemRL`.
- Python environment: `uv` with `UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl`.
- Model endpoint: OpenAI-compatible API.
- Model: `gpt-5`.
- Benchmark split: `vendor/memrl/configs/bigcodebench/splits/sanity_two.json`.
- Tasks: `BigCodeBench/1`, `BigCodeBench/2`.
- Epochs: `2`.
- Completion budget: `8192`.

Commands used the same `run_social_bcb.py` entrypoint with these variant
differences:

| Variant | Retrieval args | Output root |
| --- | --- | --- |
| `no_memory` | `--retrieve_k 0` | `/home/ykz/smemrl-results/ablation_sanity_20260508/no_memory` |
| `shared_retrieval` | `--retrieve_k 1 --disable_role_retrieval` | `/home/ykz/smemrl-results/ablation_sanity_20260508/shared_retrieval` |
| `role_retrieval` | `--retrieve_k 1` | `/home/ykz/smemrl-results/ablation_sanity_20260508/role_retrieval` |

Results:

| Variant | Epoch 1 pass@1 | Epoch 2 pass@1 | Epoch 2 retrieval mode | Epoch 2 dual-Q source |
| --- | ---: | ---: | --- | --- |
| `no_memory` | `1.00` | `1.00` | no selected memories | none |
| `shared_retrieval` | `0.50` | `1.00` | `retrieve_query` | `s_memrl_social_bcb_task` |
| `role_retrieval` | `1.00` | `0.50` | `role_retrieve_query` | `s_memrl_social_bcb_role_task` |

Key observations:

- All three variants completed the full MemRL BCB loop: generation,
  BigCodeBench evaluation, social-credit logging, memory writing, and final
  snapshot persistence.
- `shared_retrieval` retrieved one memory per task in epoch 2 and updated
  retrieved memories with task-level average social credit.
- `role_retrieval` retrieved one memory per task in epoch 2; the trace recorded
  Planner/Coder/Reviewer role retrievals and updated retrieved memories with
  role-attributed social credit.
- The two-task result is only a pipeline sanity check, not a performance claim.
  The `role_retrieval` timeout on `BigCodeBench/2` shows why the next useful
  step is a scripted small ablation over more tasks, with per-task failure
  categorization.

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

## 2026-05-10 MemRL API robustness patch

The 20-task three-variant MemRL ablation encountered provider-side API instability:

- `openai.APITimeoutError`
- `openai.APIConnectionError`
- SSL EOF / handshake timeout errors
- tenacity retry exhaustion during core generation and social critic calls

Engineering follow-up:

- Added configurable OpenAI-compatible client timeout and SDK retry count for LLM and embedding providers.
- Increased default outer LLM/embedding retry attempts and backoff windows for long-running benchmark jobs.
- Added ablation runner `--continue-on-error` so failed variants write `variant_failure.json` and still appear in the aggregate summary.
- Added `--skip-existing` for safe reruns that should not overwrite completed variants.
- Replaced pipe-streamed child logging with file logging plus periodic heartbeat output, avoiding hangs when a completed MemRL child leaves stdout descriptors open during shutdown.

Validated with WSL:

```bash
PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl \
UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl \
uv run pytest
```

Result: `69 passed`.

Follow-up observation from the 20-task robust run:

- Output: `/home/ykz/smemrl-results/memrl_bcb_ablation_20task_robust_20260510_111254`
- `no_memory` completed before the suite process hung in stdout pipe cleanup.
- `no_memory` epoch 1: `10/20`, pass@1 `0.50`.
- `no_memory` epoch 2: `12/20`, pass@1 `0.60`.
- `shared_retrieval` and `role_retrieval` had not started, so the run can be resumed with `--skip-existing`.

## 2026-05-10 MemRL 20-task robust ablation completed

Output:

- `/home/ykz/smemrl-results/memrl_bcb_ablation_20task_robust_20260510_111254`

Final aggregate:

| Variant | Epoch 1 pass@1 | Epoch 2 pass@1 | Final pass | Final failures |
| --- | ---: | ---: | ---: | --- |
| `no_memory` | `0.50` | `0.60` | `12/20` | `8 wrong_answer` |
| `shared_retrieval` | `0.55` | `0.60` | `12/20` | `8 wrong_answer` |
| `role_retrieval` | `0.60` | `0.60` | `12/20` | `8 wrong_answer` |

Run health:

- No final evaluation timeout, dependency error, 401, 429, `APITimeoutError`, `APIConnectionError`, or `RetryError` was observed in the completed runs.
- `no_memory` used `retrieve_k=0`; it still writes memory snapshots, but selected/injected memory count and Q-update count are `0`.
- `shared_retrieval` used task-level retrieval in epoch 2: `20` retrieved, `20` selected, `20` dual-Q updates.
- `role_retrieval` used Planner/Coder/Reviewer role-specific retrieval traces in epoch 2: `20` retrieved, `20` selected, `20` dual-Q updates.
- Role traces include role-specific queries for `planner`, `coder`, and `reviewer`; the final selected memory is still a unified task-level selected memory for Q update.

Interpretation:

- The run validates the end-to-end MemRL-based S-MemRL pipeline on real BigCodeBench tasks.
- The final pass set is identical across all three variants: tasks `1-5`, `9`, `11`, `14`, `16`, and `18-20` pass; tasks `6-8`, `10`, `12-13`, `15`, and `17` fail.
- This means the current memory mechanisms are active and instrumented, but this 20-task sample does not show a measurable final accuracy gain from shared or role retrieval.
- The run should be treated as a pipeline sanity/diagnostic result, not as paper evidence that S-MemRL improves BigCodeBench accuracy.

Immediate next experimental implications:

- Increase task count and/or use multiple random splits to reduce small-sample noise.
- Compare final accuracy and per-task transitions across epochs, not only final pass@1.
- Inspect retrieved memory content for failed tasks to determine whether the memory is too generic, too same-task-specific, or simply not influential enough in the prompts.
- Consider stronger memory intervention: higher `retrieve_k`, role-private memory pools, reviewer repair loops, or train/test transfer splits after the pipeline is stable.

## 2026-05-10 Repair-loop role-retrieval sanity run

Output:

- `/home/ykz/smemrl-results/smemrl_repair_role_sanity_20260510`

Command shape:

```bash
PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl \
UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl \
OPENAI_BASE_URL=https://az.gptplus5.com/v1 \
S_MEMRL_CHAT_MODEL=gpt-5 \
uv run python -m s_memrl.experiments.memrl_bcb_ablation.run \
  --output /home/ykz/smemrl-results/smemrl_repair_role_sanity_20260510 \
  --task-count 2 \
  --task-offset 1 \
  --epochs 2 \
  --variants role_retrieval \
  --max-tokens 8192 \
  --critic-max-tokens 4096 \
  --eval-timeout 20 \
  --untrusted-hard-timeout 40 \
  --continue-on-error \
  --heartbeat-seconds 30
```

Result:

| Variant | Epoch 1 pass@1 | Epoch 2 pass@1 | Final pass |
| --- | ---: | ---: | ---: |
| `role_retrieval` | `1.00` | `1.00` | `2/2` |

Run health:

- No 401, 429, `APITimeoutError`, `APIConnectionError`, `RetryError`, traceback, or social critic failure was observed.
- The recurring `None of PyTorch, TensorFlow >= 2.0, or Flax...` line is a benign transformers/tokenizer warning and did not affect the OpenAI-compatible API path.

Mechanism checks:

- The new rollout produced four trace agents in epoch 2:
  - `planner`, role `Planner`, phase `planning`
  - `coder`, role `Coder`, phase `implementation`
  - `reviewer`, role `Reviewer`, phase `review`
  - `coder_repair`, role `Coder`, phase `repair`
- `final_code_present=true` for both epoch-2 samples.
- Epoch 1 retrieved no memories, as expected for an empty store.
- Epoch 2 retrieved role-private memories: each task selected `3` memories, one each for Planner, Coder, and Reviewer.
- Epoch 2 dual-Q updates were role-attributed:
  - Planner-selected memory updated from Planner social credit.
  - Coder-selected memory updated from Coder social credit.
  - Reviewer-selected memory updated from Reviewer social credit.
- Final snapshot contains `16` memories:
  - `4` shared/global memories
  - `4` planner-private memories
  - `4` coder-private memories
  - `4` reviewer-private memories

Interpretation:

- This run validates the new S-MemRL v2 mechanics on real API calls: role-private memory creation, role-filtered retrieval, reviewer feedback, Coder Repair, social credit logging, and dual-Q updates all execute end-to-end.
- This is still a sanity run, not an efficacy result, because the task count is only `2` and both tasks are easy for GPT-5.
- The next meaningful experiment should compare repair-loop on/off and role-private on/off on a larger but still manageable split.

## 2026-05-12 Repair-loop 20-task ablation

Output:

- `/home/ykz/smemrl-results/smemrl_v2_repair_20task_20260511`

Compared baseline:

- `/home/ykz/smemrl-results/memrl_bcb_ablation_20task_robust_20260510_111254`

Final aggregate:

| Variant | Old no-repair final | Repair-loop final | Delta | Final failures |
| --- | ---: | ---: | ---: | --- |
| `no_memory` | `12/20` | `12/20` | `+0` | `8 wrong_answer` |
| `shared_retrieval` | `12/20` | `11/20` | `-1` | `9 wrong_answer` |
| `role_retrieval` | `12/20` | `12/20` | `+0` | `8 wrong_answer` |

Run health:

- No `HTTP 4xx/5xx`, 401, 429, `APITimeoutError`, `APIConnectionError`, `RetryError`, traceback, or child-process failure was observed in the runner logs.
- All three variants completed `2` epochs and produced full `summary.json`, `aggregate_metrics.csv`, `task_failures.csv`, `samples.jsonl`, `memory_retrieval.jsonl`, and `social_credit.jsonl` artifacts.
- Epoch-2 retrieval behaved as configured:
  - `no_memory`: selected memory count `0` for all 20 tasks.
  - `shared_retrieval`: selected memory count `1` for all 20 tasks.
  - `role_retrieval`: selected memory count `3` for 19 tasks and `2` for 1 task, reflecting Planner/Coder/Reviewer role-private retrieval.

Per-task movement versus the old no-repair 20-task run:

| Variant | Epoch | Gained pass tasks | Lost pass tasks |
| --- | ---: | --- | --- |
| `no_memory` | `1` | `BigCodeBench/9`, `BigCodeBench/11` | `BigCodeBench/2` |
| `no_memory` | `2` | `BigCodeBench/7` | `BigCodeBench/11` |
| `shared_retrieval` | `1` | none | none |
| `shared_retrieval` | `2` | none | `BigCodeBench/2` |
| `role_retrieval` | `1` | `BigCodeBench/7` | `BigCodeBench/2` |
| `role_retrieval` | `2` | `BigCodeBench/7` | `BigCodeBench/11` |

Repair-loop activity:

| Variant | Epoch 2 reviewer says "No repair needed" | Epoch 2 Coder Repair changed code | Epoch 2 unchanged failures |
| --- | ---: | ---: | ---: |
| `no_memory` | `18/20` | `3/20` | `6` |
| `shared_retrieval` | `17/20` | `4/20` | `6` |
| `role_retrieval` | `12/20` | `10/20` | `2` |

Notable task-level observations:

- `BigCodeBench/7` is the main positive repair-loop signal.
  - It changed from fail to pass in both `no_memory` and `role_retrieval`.
  - In `role_retrieval`, Reviewer gave actionable feedback about the expected empty-data exception behavior, and Coder Repair changed the implementation.
- `BigCodeBench/11` is the main negative repair-loop signal.
  - It changed from pass to fail in both `no_memory` and `role_retrieval`.
  - Reviewer focused on stylistic or speculative risks such as broad `try/except`, global RNG mutation, validation order, and custom exception messages.
  - The repaired code used a local `random.Random(0)` pattern, but the hidden tests expected values consistent with the original/random-mocked behavior; this made the repair direction harmful.
- `shared_retrieval` lost `BigCodeBench/2`.
  - Reviewer said "No repair needed".
  - The code generated random lowercase keys and allowed duplicate-key overwrites, causing missing provided letters in hidden tests.
  - This is not primarily a repair failure; it is a planning/review failure where the reviewer failed to catch a concrete interface invariant.
- Role retrieval changed code much more often than shared/no-memory (`10/20` vs `3-4/20` in epoch 2), so role-private memory is influencing the process. The influence is not yet reliably beneficial.

Interpretation:

- This run does not show an accuracy gain from the current repair-loop design. The headline result remains essentially flat: `12/20`, `11/20`, `12/20`.
- The result should not be read as "S-MemRL has no effect." It shows that the new mechanism changes collaborative behavior, especially under role-private retrieval, but the changed behavior is not well calibrated to hidden-test success.
- The current reviewer is too conservative on many wrong answers: most epoch-2 samples still say "No repair needed", including some failures.
- When the reviewer does intervene, it sometimes optimizes for general software-engineering cleanliness rather than benchmark-specific behavioral contracts. That creates harmful repairs like `BigCodeBench/11`.
- The next engineering target should be to make the repair loop evidence-driven:
  - Evaluate the initial Coder draft separately before repair.
  - Provide the Reviewer with public-test failure output when available.
  - Record `coder_pass`, `repair_pass`, and `repair_delta` as first-class metrics.
  - Add reviewer-action categories such as `interface_contract`, `exception_contract`, `determinism`, `mocking_behavior`, `format`, and `style_only`.
  - Penalize or ignore reviewer memories that repeatedly trigger `style_only` repairs without improving pass status.
