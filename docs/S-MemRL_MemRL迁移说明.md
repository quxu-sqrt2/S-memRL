# S-MemRL MemRL Migration Notes

## Repository Layout Decision

`external/MemRL` is a complete upstream Git repository and is ignored by the
main S-MemRL repository. Direct edits there are not visible to the main repo.

To make future S-MemRL changes commit-friendly, MemRL has been imported as a
squashed Git subtree under:

```text
vendor/memrl
```

This avoids a nested `.git` directory while preserving an upstream-sync path.
Future S-MemRL-on-MemRL source changes should be made under `vendor/memrl`,
not under `external/MemRL`.

## First Integration Milestone

The first milestone keeps the original MemRL BigCodeBench runtime-learning
pipeline and replaces only the single-agent generation step.

Reused from MemRL:

- BigCodeBench data loading and train/validation split.
- Official BigCodeBench sanitize/evaluate helpers.
- Memory retrieval through `MemoryService.retrieve_query`.
- Value/Q updates through `MemoryService.update_values`.
- Memory writing through `MemoryService.add_memories`.
- Train phase updates memory; validation phase freezes memory.
- Checkpoint and per-epoch result output.

New S-MemRL extension:

- `vendor/memrl/memrl/run/social_bcb_runner.py`
- `vendor/memrl/run/run_social_bcb.py`

`SocialBCBRunner` subclasses the original `BCBRunner` and overrides
`_generate_raw()` with a lightweight multi-agent rollout:

```text
Planner -> Coder -> Reviewer -> Coder Repair -> final code
```

The returned raw response starts with the final code block so the upstream
BigCodeBench extraction path remains compatible. The complete multi-agent
transcript is appended after the code block and therefore becomes available to
MemRL memory builders as the trajectory.

The transcript now contains both:

- `[S-MEMRL TRACE JSON]`: one compact JSON object with schema
  `s_memrl.social_bcb_trace.v1`, agent ids, roles, phases, per-role outputs,
  and whether final code was extractable.
- `[S-MEMRL TRACE TEXT]`: the readable Planner/Coder/Reviewer/Coder Repair blocks for
  inspection and memory summarization.

The critic receives a bounded view of this trace: long task prompts, role
outputs, and final code previews are truncated before the LLM-MCA call. This
keeps per-task social credit more stable and reduces completion truncation.

## What This Version Is

This is a first bridge from MemRL to S-MemRL:

- Multi-agent rollout is now inside the MemRL BCB pipeline.
- Memory write/update/evaluate mechanics remain upstream-compatible.
- The social runner can run the existing S-MemRL LLM-MCA critic after each task
  and write per-role social credit to `social_credit.jsonl`.
- New memories now carry `q_axes_version`, `q_private`, and `q_social`
  metadata. `q_value` is still preserved as the original MemRL compatibility
  field.
- The social BCB config enables dual-Q retrieval utility:
  `utility = (1 - social_lambda) * q_private + social_lambda * q_social`.
  Non-social MemRL configs keep `use_dual_q: false` by default.
- The social runner now performs role-specific retrieval for Planner, Coder,
  and Reviewer by default. Each role gets its own memory context and the trace
  records each role's selected memory ids.
- Reviewer now produces repair feedback instead of acting as the final code
  author. A Coder Repair step receives Planner notes, original code, and
  Reviewer feedback, then emits the final code block.
- The original MemRL `BCBRunner` remains available for baseline runs.

This is not yet the complete S-MemRL algorithm:

- Retrieval is now role-specific for Planner/Coder/Reviewer in the social BCB
  runner, but memory visibility is not yet role-scoped private/shared.
- The original MemRL `q_value` update path is still preserved for compatibility.
- `q_private / q_social` are stored on new memories and can be used by retrieval
  when `rl_config.use_dual_q` is enabled.
- LLM-MCA per-role social credit is logged and attached to samples/metadata,
  and retrieved memories receive an EMA update on `q_private/q_social`.
- Retrieved-memory dual-Q updates use role retrieval when available: if a memory
  is retrieved by one or more roles, its `q_social` reward is the average social
  credit of those roles. If role retrieval is disabled, the runner falls back to
  task-level average social credit.
- Memory visibility is not yet role-scoped private/shared.

## Next Milestones

Completed integration milestones:

- WSL `run_social_bcb.py` sanity checks.
- Planner/Coder/Reviewer role-specific retrieval.
- Social-credit logging and retrieved-memory `q_social` updates.
- `q_private` and `q_social` metadata while preserving MemRL `q_value`.
- Dual-Q retrieval scoring:

```text
score = w_sim * similarity + w_q * ((1 - lambda_social) * q_private + lambda_social * q_social)
```

Next milestones:

1. Add private/shared memory visibility and promotion rules.
2. Add larger ablation scripts for no-memory, shared retrieval, role retrieval,
   and dual-Q settings.
3. Add per-task failure categorization from stderr, generated code, and social
   trace.

## Verification So Far

Install the minimal MemRL runtime dependencies in the WSL environment:

```bash
export UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl
uv sync --extra dev --extra memrl
```

Current lightweight verification:

```bash
uv run pytest
```

Result:

```text
55 passed
```

The new unit test checks that `SocialBCBRunner` returns the Reviewer final code
as the first code block, which is required for compatibility with the upstream
BigCodeBench extraction path.

## First Live Sanity Run

Command shape, with secrets supplied only through environment variables:

```bash
PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl \
OPENAI_API_KEY=... \
OPENAI_BASE_URL=https://az.gptplus5.com/v1 \
S_MEMRL_CHAT_MODEL=gpt-5 \
uv run python vendor/memrl/run/run_social_bcb.py \
  --config vendor/memrl/configs/social_bcb_config.yaml \
  --subset full \
  --split instruct \
  --epochs 1 \
  --split_file vendor/memrl/configs/bigcodebench/splits/sanity_one.json \
  --data_path vendor/memrl/data/bigcodebench/bigcodebench_full.jsonl \
  --retrieve_k 0 \
  --max_tokens 8192 \
  --critic_max_tokens 4096 \
  --eval_timeout 20 \
  --untrusted_hard_timeout 40
```

Result:

```text
BigCodeBench/1 train: 1/1 pass, pass@1 = 1.0
```

The sanity run completed the full bridge path:

- Planner/Coder/Reviewer GPT-5 rollout.
- Final code extraction by upstream MemRL/BigCodeBench logic.
- Official BigCodeBench evaluation.
- LLM-MCA social credit logging in `epoch*/train/social_credit.jsonl`.
- MemRL memory write through `MemoryService.add_memories`.
- Embedding write and local Qdrant-backed memory cube creation.
- Snapshot/local cache save.
- Verified WSL-native runtime paths after the launcher fix:
  - MemOS user DB: `<run_dir>/runtime/memos_home/.memos/memos_users.db`
  - Active MemRL cube: `<run_dir>/runtime/mem_cubes/...`
- Checkpoint snapshots: `<run_dir>/epoch*/snapshot/...` and
  `<run_dir>/snapshot/final/...`

The first live social-credit sanity run with bounded critic payloads produced
non-missing role scores and no critic warnings for `BigCodeBench/1`.

A later live 1-task, 2-epoch sanity run with `retrieve_k=1` confirmed the closed
loop: epoch 2 retrieved the epoch 1 memory and wrote `dual_q_updates` to
`social_credit.jsonl`; the final snapshot showed `q_private_visits=1`,
`q_social_visits=1`, and `q_axes_update_source=s_memrl_social_bcb_task` on the
retrieved memory.

To compare against the original shared retrieval path while keeping the social
rollout, pass `--disable_role_retrieval`.

A live role-retrieval sanity run with 1 task, 2 epochs, and `retrieve_k=1`
confirmed the new path:

- epoch 2 logged `retrieval_trace.mode = role_retrieve_query`.
- Planner, Coder, and Reviewer each recorded selected memory ids in
  `social_credit.jsonl`.
- The retrieved memory was updated with
  `q_axes_update_source=s_memrl_social_bcb_role_task`.

## Next-Stage Role-Private Memory

The S-MemRL runner now writes explicit memory visibility metadata:

- Task-level memories are marked as `s_memrl_memory_tier=shared` and
  `s_memrl_owner_role=global`.
- Each evaluated multi-agent trace also emits Planner/Coder/Reviewer
  role-private memory payloads through `s_memrl_role_memories`.
- `MemoryService.add_memories()` expands those payloads into additional
  private memory items with `s_memrl_memory_tier=private` and owner roles
  `planner`, `coder`, or `reviewer`.
- Role retrieval passes the requested role to `retrieve_query()`, so a role sees
  shared/global memory plus its own private memory. Shared retrieval passes no
  role and therefore does not see role-private memories.
- Retrieval broadens the pre-filter similarity window before applying role
  visibility, so another role's private memory cannot starve the requested role
  when `retrieve_k` is small.
- Dual-Q updates can promote private memories to shared when `q_social` stays
  high after enough visits, or demote non-global shared memories when social
  utility drops below the demotion threshold.

This is the first implementation of the role-private/shared memory boundary. It
still keeps the existing global task memory for MemRL compatibility and for
shared-retrieval baselines.

## Reviewer Repair Loop

The social BCB rollout now uses:

```text
Planner -> Coder -> Reviewer -> Coder Repair -> final code
```

Semantics:

- `Planner` extracts constraints and likely hidden-test risks.
- `Coder` writes the initial implementation.
- `Reviewer` gives concise actionable repair feedback and should not return a
  full replacement solution.
- `Coder Repair` applies the feedback and returns the final fenced Python code.

The trace includes a fourth agent id, `coder_repair`, with role `Coder` and
phase `repair`. It is included in LLM-MCA social credit assignment and in the
task-level average `q_social`, while role-private memory creation remains scoped
to Planner/Coder/Reviewer owner pools for now. Repair uses the Coder memory
context, so Coder private/shared memories can influence both initial
implementation and repair.

CLI controls:

- `run_social_bcb.py --disable_repair_loop` restores the previous
  reviewer-final-code behavior.
- `s_memrl.experiments.memrl_bcb_ablation.run --disable-repair-loop` applies
  that setting to all ablation variants.

WSL output behavior:

- If `run_social_bcb.py` is launched from a Windows-mounted repo path such as
  `/mnt/d/...` and no explicit `--output_dir` is passed, the launcher now writes
  results under `/home/<user>/smemrl-results`.
- The launcher also places the active MemOS user database, active MemRL cube, and
  active Qdrant local directory under the current run's `runtime/` directory.
  This keeps both live memory state and snapshots off drvfs.
- Override with `S_MEMRL_OUTPUT_DIR=/some/native/path` for a shared default, or
  pass `--output_dir` when a specific location is intended.
