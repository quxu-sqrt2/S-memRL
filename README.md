# S-MemRL

S-MemRL is a prompt-only research prototype for multi-agent collaborative memory reinforcement learning.

The project does not train, fine-tune, or otherwise update LLM parameters. Learning happens only through non-parametric updates to external memory utilities:

- `q_private`: task-local usefulness for an agent role.
- `q_social`: collaboration usefulness for the whole agent team.

See the engineering guide at `docs/S-MemRL_工程实施指南.md` for the implementation contract.

## Local Setup

Recommended WSL setup keeps the repository on the Windows drive while storing the virtual environment in the WSL home directory:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd /mnt/d/mywork/lwwgroup/S-MemRL
export UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl
uv sync --extra dev
uv run pytest
```

Classic `venv` setup also works:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
python -m pytest
```

For LLM-backed experiments, configure an OpenAI-compatible endpoint through environment variables:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://az.gptplus5.com/v1"
export S_MEMRL_CHAT_MODEL="gpt-5"
export S_MEMRL_MAX_TOKENS="8192"
```

Secrets must not be written into repository files.

## Offline Verification

The current implementation has an offline test suite and does not require an API key:

```bash
python -m pytest
```

Run the first synthetic retrieval ablation:

```bash
python -m s_memrl.experiments.synthetic_retrieval.run --output results/synthetic_retrieval_dev
```

Run the toy Planner/Coder/Reviewer collaboration loop in deterministic scripted mode:

```bash
python -m s_memrl.experiments.toy_collab.run --output results/toy_collab_dev
```

Run the same toy loop with the configured live OpenAI-compatible API:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://az.gptplus5.com/v1"
export S_MEMRL_CHAT_MODEL="gpt-5"
export S_MEMRL_MAX_TOKENS="8192"
python -m s_memrl.experiments.toy_collab.run --live-api --output results/toy_collab_live
```

Run the first real benchmark smoke test on the local BigCodeBench data copied from MemRL:

```bash
python -m s_memrl.experiments.bigcodebench_mini.run --output results/bigcodebench_mini_oracle
```

Run the BigCodeBench mini ablation suite in deterministic oracle mode:

```bash
python -m s_memrl.experiments.bigcodebench_mini.run \
  --variants no_memory private_only social_memory \
  --output results/bigcodebench_mini_ablation_oracle
```

Run the same BigCodeBench mini benchmark with the configured live API:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://az.gptplus5.com/v1"
export S_MEMRL_CHAT_MODEL="gpt-5"
export S_MEMRL_MAX_TOKENS="8192"
export S_MEMRL_CHAT_MAX_RETRIES="10"
export S_MEMRL_CHAT_RETRY_BACKOFF_SECONDS="1"
python -m s_memrl.experiments.bigcodebench_mini.run \
  --live-api \
  --variants no_memory private_only social_memory \
  --output results/bigcodebench_mini_ablation_live
```

The experiments write:

- `metrics.csv`
- `summary.md`
- `memories.jsonl`
- `cases.jsonl`
- `memories_final.jsonl`
- `trajectories/*.jsonl`
- `retrieval_logs.jsonl`
- `episode_summaries.jsonl`

The `results/` directory is intentionally ignored by git except for `results/.gitkeep`.
