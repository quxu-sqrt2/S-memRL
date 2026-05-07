# External Repositories

This project keeps upstream research repositories outside the main git history.
Clone them into `external/` when needed.

## MemRL

- URL: https://github.com/MemTensor/MemRL.git
- Local path: `external/MemRL`
- Branch inspected: `main`
- Commit inspected: `d9de7b00c9ef8c9911ef56975843f5bfa671773f`
- Role: reference implementation for runtime RL over episodic memory.

Clone command:

```bash
git clone https://github.com/MemTensor/MemRL.git external/MemRL
git -C external/MemRL checkout d9de7b00c9ef8c9911ef56975843f5bfa671773f
```

## MARTI

- URL: https://github.com/TsinghuaC3I/MARTI.git
- Local path: `external/MARTI`
- Branch inspected: `main`
- Commit inspected: `a2fe2c7b9ec46cf24769c90575c51d847f41d04e`
- Role: architecture reference only. MARTI runtime is intentionally not part of the S-MemRL execution path because this project does not train model policies.

Clone command:

```bash
git clone https://github.com/TsinghuaC3I/MARTI.git external/MARTI
git -C external/MARTI checkout a2fe2c7b9ec46cf24769c90575c51d847f41d04e
```
