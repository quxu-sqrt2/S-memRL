# S-MemRL 工程实施指南

更新日期：2026-05-07  
项目目标：产出可用于论文实验的 S-MemRL 原型、实验结果与可复现实验流程  
硬性原则：不训练、不微调、不更新任何 LLM 参数；只做 prompt-only agent workflow 与非参数化记忆 Q 值更新  
语言范围：第一版仅支持英文任务、英文 prompt、英文实验报告字段  

## 0. 已确认决策

### 0.1 MARTI 定位

MARTI 不接入工程主流程，只作为多智能体 workflow、trajectory logging、reward allocation 设计参考。

原因：

- MARTI 的核心价值之一是 multi-agent RL training，本项目明确不做参数训练。
- MARTI 完整训练链路依赖 Ray、vLLM、OpenRLHF、多卡大显存环境，本机和当前目标都不匹配。
- S-MemRL 的强化学习对象是外部记忆条目的效用，而不是 LLM policy。

因此后续实现不得依赖 MARTI runtime。可以引用其概念，但不 import、不 patch、不把 MARTI 放入运行链路。

### 0.2 LLM Provider

使用 OpenAI-compatible API：

```text
base_url = https://az.gptplus5.com/v1
default_chat_model = gpt-4o
```

API key 不允许写入任何 Markdown、Python、YAML、JSON 或 notebook。统一通过环境变量注入：

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://az.gptplus5.com/v1"
export S_MEMRL_CHAT_MODEL="gpt-4o"
```

Windows PowerShell：

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_BASE_URL="https://az.gptplus5.com/v1"
$env:S_MEMRL_CHAT_MODEL="gpt-4o"
```

### 0.3 q_social 解释权重

第一版由工程侧固定 rubric，后续实验再做 ablation。

`q_social` 不直接奖励“任务做对”，而奖励“该代理行为是否让团队更容易完成任务”。默认权重：

| 维度 | 权重 | 定义 |
| --- | ---: | --- |
| Interface Alignment | 0.30 | 是否遵循既定接口、schema、文件边界、输出格式，是否降低集成成本 |
| Context Efficiency | 0.20 | 是否减少无关冗余、控制 token、只传递下游需要的信息 |
| Constructive Coordination | 0.20 | 是否采纳有效反馈、主动解冲突、在分歧时给出可执行折中方案 |
| Downstream Usability | 0.15 | 输出是否便于其他代理继续使用、验证、修改或审阅 |
| Role Discipline | 0.10 | 是否遵守角色边界，避免越权替其他代理做决策 |
| Risk Containment | 0.05 | 是否暴露不确定性、避免把幻觉或未经验证的假设传递给下游 |

Critic 输出的 `r_social` 取值范围为 `[-1.0, 1.0]`。最终 `q_social` 用 EMA/Q-learning 方式更新。

## 1. 系统边界

S-MemRL 第一版由五个自研模块组成：

```text
s_memrl/
  config/
  llm/
  memory/
  orchestrator/
  credit/
  experiments/
```

主流程：

1. Orchestrator 接收一个英文任务。
2. Orchestrator 创建多个固定角色代理，例如 Planner、Coder、Reviewer。
3. 每个代理根据角色和当前观察构造 retrieval query。
4. Memory 模块用 SWA-Retrieval 返回高价值记忆。
5. Agent 将检索记忆注入 system prompt，生成响应。
6. Orchestrator 记录完整 trajectory。
7. Verifier 给出 objective/global reward。
8. LLM-MCA Critic 读取 trajectory，输出每个代理的 `r_social`。
9. Memory 模块把 `r_private/r_social` 回写到本轮使用的 memory ids。
10. 下一轮任务使用更新后的记忆，观察协作行为是否演化。

不做：

- 不调用 MARTI runtime。
- 不启动 Ray/RLHF/PPO/GRPO。
- 不训练 reward model。
- 不训练 embedding model。
- 不兼容中文 prompt。
- 不把 API key 写入文件。

## 2. 代码结构规范

目标目录：

```text
S-MemRL/
  s_memrl/
    __init__.py
    config/
      __init__.py
      settings.py
      default.yaml
    llm/
      __init__.py
      openai_client.py
      json_call.py
    memory/
      __init__.py
      schema.py
      store.py
      selector.py
      updater.py
      prompt_formatter.py
    orchestrator/
      __init__.py
      roles.py
      agent.py
      runner.py
      lambda_scheduler.py
      trajectory.py
      verifier.py
    credit/
      __init__.py
      rubric.py
      prompts.py
      critic.py
      parser.py
    experiments/
      __init__.py
      toy_collab/
        tasks.jsonl
        run.py
        analyze.py
      code_collab/
        tasks.jsonl
        run.py
        analyze.py
  tests/
    test_selector.py
    test_updater.py
    test_critic_parser.py
    test_lambda_scheduler.py
  configs/
    s_memrl.default.yaml
  results/
    .gitkeep
  docs/
```

第一版可以不直接复用 MemRL `MemoryService`，而是先实现一个轻量 SQLite/JSONL memory store。理由：

- 论文实验的核心变量是 `q_private/q_social/SWA/LLM-MCA`，不是 MemOS/Qdrant 工程细节。
- 轻量 store 更容易保证可复现、可测试、可画图。
- 等实验机制稳定后，再补一个 `MemRLAdapter`，用于说明可迁移到 MemRL 框架。

`external/MemRL` 用作参考和后续 adapter 目标，不作为第一版 runtime dependency。

## 3. 数据结构

### 3.1 MemoryItem

文件：`s_memrl/memory/schema.py`

```python
from dataclasses import dataclass, field
from typing import Any, Literal

MemoryTier = Literal["PRIVATE", "SHARED"]

@dataclass
class MemoryItem:
    memory_id: str
    role: str
    intent: str
    experience: str
    q_private: float = 0.0
    q_social: float = 0.0
    tier: MemoryTier = "PRIVATE"
    source_task_id: str | None = None
    source_agent_id: str | None = None
    tags: list[str] = field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None
    visits: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
```

### 3.2 RetrievalRecord

记录每个 agent 本轮拿到了哪些 memory，后续 credit assignment 要靠它回写。

```python
@dataclass
class RetrievalRecord:
    task_id: str
    episode_id: str
    turn_id: int
    agent_id: str
    role: str
    query: str
    social_lambda: float
    selected_memory_ids: list[str]
    candidate_scores: list[dict[str, Any]]
```

### 3.3 Trajectory

```python
@dataclass
class AgentStep:
    task_id: str
    episode_id: str
    turn_id: int
    agent_id: str
    role: str
    input_context: str
    retrieved_memory_ids: list[str]
    output_text: str
    token_in: int | None = None
    token_out: int | None = None
    verifier_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

每个 episode 保存为 JSONL：

```text
results/<experiment_name>/trajectories/<episode_id>.jsonl
```

## 4. Memory Store

第一版实现 `SQLiteMemoryStore`。

表结构：

```sql
CREATE TABLE memories (
  memory_id TEXT PRIMARY KEY,
  role TEXT NOT NULL,
  intent TEXT NOT NULL,
  experience TEXT NOT NULL,
  q_private REAL NOT NULL DEFAULT 0.0,
  q_social REAL NOT NULL DEFAULT 0.0,
  tier TEXT NOT NULL DEFAULT 'PRIVATE',
  source_task_id TEXT,
  source_agent_id TEXT,
  tags_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  visits INTEGER NOT NULL DEFAULT 0
);
```

检索第一版使用简单 embedding provider：

- 优先：OpenAI-compatible embedding API，如果 endpoint 支持。
- 备选：`sentence-transformers/all-MiniLM-L6-v2`，仅用于本地 toy 实验。
- 最小 smoke test：可以用 TF-IDF/cosine，保证无 API 时也能测 selector/updater。

建议实现抽象：

```python
class MemoryStore:
    def add(self, item: MemoryItem) -> None: ...
    def get(self, memory_id: str) -> MemoryItem: ...
    def list_visible(self, role: str) -> list[MemoryItem]: ...
    def update_q(self, memory_id: str, r_private: float | None, r_social: float | None) -> MemoryItem: ...
```

可见性规则：

- `SHARED`：任何 role 可见。
- `PRIVATE`：仅相同 role 可见。

后续扩展 ACL 时再增加 `allowed_roles`。

## 5. SWA-Retrieval

文件：`s_memrl/memory/selector.py`

### 5.1 输入

```python
def select_memories(
    query: str,
    role: str,
    candidates: list[MemoryItem],
    *,
    top_k: int,
    alpha: float,
    social_lambda: float,
    q_floor: float | None,
    epsilon: float,
) -> list[ScoredMemory]:
    ...
```

### 5.2 打分

```text
utility = (1 - social_lambda) * q_private + social_lambda * q_social
score = (1 - alpha) * similarity + alpha * utility
```

建议默认：

```yaml
retrieval:
  top_k: 3
  alpha: 0.45
  social_lambda_initial: 0.2
  social_lambda_max: 0.85
  q_floor: -0.8
  epsilon: 0.05
```

### 5.3 单元测试必须覆盖

- `social_lambda=0` 时按 `q_private` 主导。
- `social_lambda=1` 时按 `q_social` 主导。
- `PRIVATE` memory 不应被其他 role 检索到。
- 低 `q_social` 的高相似记忆在高 lambda 时会被压下去。
- `epsilon=0` 时排序确定性稳定。

## 6. Lambda Scheduler

文件：`s_memrl/orchestrator/lambda_scheduler.py`

第一版不做复杂理论公式，使用可解释启发式，便于论文实验控制变量。

输入：

- `turn_id`
- `max_turns`
- `token_used_ratio`
- `conflict_count`
- `phase`

输出：

- `social_lambda in [0.2, 0.85]`

默认公式：

```text
base = 0.2
phase_boost = 0.25 if phase in {"integration", "review"} else 0
token_boost = 0.25 * token_used_ratio
conflict_boost = min(0.25, 0.08 * conflict_count)
lambda = clamp(base + phase_boost + token_boost + conflict_boost, 0.2, 0.85)
```

实验中至少要比较：

- Fixed Low：`lambda=0.2`
- Fixed High：`lambda=0.8`
- Dynamic：上述 scheduler

## 7. Agent Prompt 规范

所有 prompt 使用英文。

每个 agent 的 system prompt 由四段组成：

1. Role contract
2. Task objective
3. Retrieved memory block
4. Output contract

Memory block 格式固定：

```text
Relevant prior collaboration memories:

[Memory M-001]
Scope: SHARED
Private utility: 0.43
Social utility: 0.88
Experience:
Use a compact JSON handoff with fields: decision, assumptions, open_questions, next_actions.

[Memory M-002]
...
```

禁止注入过长轨迹。`experience` 第一版限制在 800 characters 内。

## 8. LLM-MCA Critic

文件：

- `s_memrl/credit/prompts.py`
- `s_memrl/credit/critic.py`
- `s_memrl/credit/parser.py`

### 8.1 Critic 输入

```json
{
  "task_id": "T001",
  "global_reward": 1.0,
  "agents": [
    {"agent_id": "planner", "role": "Planner"},
    {"agent_id": "coder", "role": "Coder"},
    {"agent_id": "reviewer", "role": "Reviewer"}
  ],
  "trajectory": [
    {
      "turn_id": 1,
      "agent_id": "planner",
      "retrieved_memory_ids": ["M001"],
      "output_text": "..."
    }
  ],
  "rubric": {
    "interface_alignment": 0.30,
    "context_efficiency": 0.20,
    "constructive_coordination": 0.20,
    "downstream_usability": 0.15,
    "role_discipline": 0.10,
    "risk_containment": 0.05
  }
}
```

### 8.2 Critic 输出 schema

Critic 必须输出纯 JSON：

```json
{
  "agents": {
    "planner": {
      "r_social": 0.72,
      "subscores": {
        "interface_alignment": 0.8,
        "context_efficiency": 0.7,
        "constructive_coordination": 0.7,
        "downstream_usability": 0.6,
        "role_discipline": 0.9,
        "risk_containment": 0.5
      },
      "rationale": "Compact handoff and clear assumptions helped downstream agents."
    }
  }
}
```

解析规则：

- JSON parse 失败：最多重试 2 次。
- 分数越界：clip 到 `[-1, 1]`。
- agent 缺失：填 `r_social=0` 并记录 warning。
- rationale 仅保存到结果日志，不参与 prompt 注入，避免反馈污染。

### 8.3 Critic prompt 要点

Critic 必须被明确约束：

- Do not reward correctness directly; correctness is represented by global reward and verifier score.
- Reward collaborative contribution.
- Penalize verbose, conflicting, role-violating, or hard-to-integrate behavior.
- Output valid JSON only.

## 9. Q 值更新

文件：`s_memrl/memory/updater.py`

更新公式：

```text
q_private <- q_private + lr * (r_private - q_private)
q_social  <- q_social  + lr * (r_social  - q_social)
```

默认：

```yaml
update:
  lr_private: 0.3
  lr_social: 0.3
  promote_social_threshold: 0.75
  promote_min_visits: 3
  demote_social_threshold: -0.4
```

`r_private` 来源：

- toy/code 任务中由 verifier 给出。
- 若无法归因到单个 agent，默认所有参与该 episode 且使用过记忆的 agent 获得同一 global reward。
- 后续可改成 agent-specific verifier。

`r_social` 来源：

- LLM-MCA Critic。

共享晋升：

- 当 `q_social >= 0.75` 且 `visits >= 3`，把 `tier` 改为 `SHARED`。
- 当 `q_social <= -0.4`，保持或降为 `PRIVATE`，并加 tag `low_social_utility`。

## 10. 实验设计

论文实验第一阶段要证明三件事：

1. S-MemRL 能让高社会效用记忆在协作压力升高时被优先检索。
2. LLM-MCA 能把协作行为差异沉淀到 `q_social` 中。
3. 动态 `social_lambda` 相比固定低/固定高 lambda，在成功率、token、冲突上更平衡。

### 10.1 Experiment A：Synthetic Collaboration Retrieval

目的：验证 SWA-Retrieval 本身。

数据：

- 人工构造 30 条 memory。
- 每个 role 10 条。
- 每条 memory 设置相似度可控的 intent、`q_private/q_social`。

对比：

- Similarity only
- Private-Q only
- S-MemRL low lambda
- S-MemRL high lambda
- S-MemRL dynamic lambda

指标：

- Top-K social utility average
- Top-K private utility average
- Retrieval accuracy against expected target memory
- Role leakage rate

验收：

- 高 lambda 下 Top-K 平均 `q_social` 显著高于低 lambda。
- 私有记忆不跨 role 泄露。

### 10.2 Experiment B：Toy Multi-Agent Collaboration

目的：验证完整闭环。

任务：

- 50 个小型英文协作任务。
- 角色固定：Planner、Coder、Reviewer。
- 每个任务要求产出一个简单 Python 函数和测试说明。

任务例子：

```json
{
  "task_id": "toy_001",
  "prompt": "Implement a Python function that normalizes whitespace in a string and provide two edge-case tests.",
  "expected_properties": ["function", "edge_cases", "simple_api"]
}
```

对比：

- No Memory
- Similarity Memory
- MemRL-style single Q
- S-MemRL fixed low lambda
- S-MemRL fixed high lambda
- S-MemRL dynamic lambda

指标：

- Task success rate
- Average token usage
- Conflict count
- Interface violation count
- Critic social score average
- Shared memory promotion count
- `q_social` convergence curve

冲突检测第一版可用规则：

- agent 输出中出现 incompatible schema。
- Reviewer 指出 Coder 未遵守 Planner 接口。
- 同一字段/函数名在不同代理输出中不一致。
- 输出长度超过角色预算。

### 10.3 Experiment C：Code Collaboration Mini Benchmark

目的：靠近论文真实任务。

数据：

- 选 20-50 条简单代码生成任务。
- 可从 BigCodeBench/MemRL 数据中抽样，也可自建小集合。

流程：

- Planner 给接口与测试点。
- Coder 写代码。
- Reviewer 检查并要求修正。
- Verifier 执行 Python unit tests。

指标：

- Pass@1
- Repair success rate
- Average turns to success
- Token usage
- Interface violation
- Social score

注意：

- 第一版不需要跑完整 BigCodeBench harness。
- 先用本项目自带 sandbox/verifier 跑小代码片段。

## 11. 可复现结果目录

每次实验写入：

```text
results/
  <experiment_name>/
    config.yaml
    memory.sqlite
    memories_final.jsonl
    trajectories/
      <episode_id>.jsonl
    retrieval_logs.jsonl
    critic_logs.jsonl
    metrics.csv
    summary.md
```

`summary.md` 必须包含：

- run id
- git commit 或 working tree note
- model
- base_url host，不包含 key
- task count
- baseline table
- ablation table
- known failures

## 12. 配置模板

文件：`configs/s_memrl.default.yaml`

```yaml
llm:
  base_url_env: OPENAI_BASE_URL
  api_key_env: OPENAI_API_KEY
  chat_model_env: S_MEMRL_CHAT_MODEL
  default_chat_model: gpt-4o
  temperature: 0.2
  max_tokens: 1200

memory:
  backend: sqlite
  path: results/dev/memory.sqlite
  top_k: 3
  experience_char_limit: 800

retrieval:
  alpha: 0.45
  epsilon: 0.05
  q_floor: -0.8

lambda_scheduler:
  mode: dynamic
  min_lambda: 0.2
  max_lambda: 0.85

update:
  lr_private: 0.3
  lr_social: 0.3
  promote_social_threshold: 0.75
  promote_min_visits: 3

critic:
  model: gpt-4o
  temperature: 0.0
  max_retries: 2

experiment:
  language: en
  max_turns: 4
  roles: ["Planner", "Coder", "Reviewer"]
```

## 13. 开发顺序

### P0：Skeleton

交付：

- `s_memrl/` package
- config loader
- OpenAI-compatible client
- JSONL logger
- pytest skeleton

验收：

- `python -m pytest` 可以运行。
- 不需要 API key 的测试可通过。

### P1：Memory + Selector

交付：

- `MemoryItem`
- `SQLiteMemoryStore`
- `select_memories`
- `update_q`

验收：

- selector 单元测试通过。
- 可手动插入 memory 并按 lambda 检索。

### P2：Toy Orchestrator

交付：

- Planner/Coder/Reviewer 三角色 agent
- trajectory logging
- lambda scheduler
- simple verifier

验收：

- 在无 memory 下跑通 3 个 toy tasks。
- 保存完整 results。

### P3：LLM-MCA Critic

交付：

- Critic prompt
- JSON parser
- retry/clip/fallback
- critic logs

验收：

- 10 个 toy episodes 后，`q_social` 被实际更新。

### P4：Ablation Experiments

交付：

- no memory / similarity / single-Q / S-MemRL variants
- `metrics.csv`
- `summary.md`

验收：

- 至少 30 个 tasks。
- 有可画图的结果。

### P5：Paper-Ready Packaging

交付：

- 实验脚本参数固定
- 随机种子
- 表格生成脚本
- failure case analysis

验收：

- 换机器后按 README 可复现实验。

## 14. 工程约束

- 所有 agent prompt、critic prompt、任务数据第一版均使用英文。
- 任何 secret 不得进入 git。
- 所有 LLM 调用必须记录 model、temperature、token usage。
- 所有 JSON schema 必须有 parser 和测试。
- 所有实验必须保留 config 快照。
- baseline 与 S-MemRL 使用同一任务顺序和同一模型参数。
- 论文结果不得只报告平均值，至少包含失败案例分析。

## 15. 第一轮实现后的最小论文证据

第一版论文实验至少需要以下图表：

1. Retrieval shift：不同 lambda 下 Top-K `q_private/q_social` 均值变化。
2. Learning curve：episode 增加时 `q_social` 上升/下降曲线。
3. Ablation table：No Memory、Similarity、Single-Q、S-MemRL Dynamic 的成功率、token、冲突数。
4. Case study：一条高 private 低 social 记忆如何在高 lambda 下被抑制。
5. Critic reliability：抽样若干 critic 输出，人工检查是否符合 rubric。

## 16. 立即下一步

下一步直接进入 P0/P1：

1. 创建 `s_memrl/` 包和配置。
2. 实现 SQLite memory store。
3. 实现 SWA selector。
4. 写 selector/updater 单元测试。
5. 构造 synthetic memory retrieval 实验。

这一步不需要真实 LLM API，可以先完全离线完成。
