# S-MemRL

S-MemRL is a prompt-only research prototype for multi-agent collaborative memory reinforcement learning.

The project does not train, fine-tune, or otherwise update LLM parameters. Learning happens only through non-parametric updates to external memory utilities:

- `q_private`: task-local usefulness for an agent role.
- `q_social`: collaboration usefulness for the whole agent team.

See the engineering guide at `docs/S-MemRL_工程实施指南.md` for the implementation contract.

## Local Setup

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
export S_MEMRL_CHAT_MODEL="gpt-4o"
```

Secrets must not be written into repository files.

