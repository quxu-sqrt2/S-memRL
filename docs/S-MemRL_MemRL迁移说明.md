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
Planner -> Coder -> Reviewer -> final code
```

The returned raw response starts with the final code block so the upstream
BigCodeBench extraction path remains compatible. The complete multi-agent
transcript is appended after the code block and therefore becomes available to
MemRL memory builders as the trajectory.

## What This Version Is

This is a first bridge from MemRL to S-MemRL:

- Multi-agent rollout is now inside the MemRL BCB pipeline.
- Memory write/update/evaluate mechanics remain upstream-compatible.
- The original MemRL `BCBRunner` remains available for baseline runs.

This is not yet the complete S-MemRL algorithm:

- Retrieval is still one shared retrieval context per task, not role-specific.
- Q update still uses the original pass/fail reward path.
- There is no `q_private / q_social` split yet.
- There is no LLM-MCA per-role social credit assignment yet.
- Memory visibility is not yet role-scoped private/shared.

## Next Milestones

1. Run a small `run_social_bcb.py` sanity check after installing MemRL
   dependencies in WSL.
2. Add role-specific retrieval:
   `planner_retrieval`, `coder_retrieval`, `reviewer_retrieval`.
3. Add per-role credit assignment using the existing S-MemRL LLM-MCA critic.
4. Add `q_private` and `q_social` metadata fields while preserving MemRL's
   `q_value` for compatibility.
5. Change retrieval scoring to:

```text
score = w_sim * similarity + w_q * ((1 - lambda_social) * q_private + lambda_social * q_social)
```

6. Add private/shared memory visibility and promotion rules.

## Verification So Far

Current lightweight verification:

```bash
uv run pytest
```

Result:

```text
54 passed
```

The new unit test checks that `SocialBCBRunner` returns the Reviewer final code
as the first code block, which is required for compatibility with the upstream
BigCodeBench extraction path.
