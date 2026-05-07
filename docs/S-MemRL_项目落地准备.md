# S-MemRL 项目落地准备记录

更新日期：2026-05-07  
工作目录：`D:\mywork\lwwgroup\S-MemRL`

## 1. 对报告核心思想的理解

报告提出的 S-MemRL 可以理解为：在不更新 LLM 权重的前提下，把 MemRL 的“情景记忆 + 强化学习式 Q 值更新”扩展到多智能体协作场景。

原始 MemRL 只维护单一 `q_value`，主要回答“这条记忆过去是否帮助我完成任务”。S-MemRL 要拆成两条价值轴：

- `q_private`：该记忆对当前代理完成自身子任务的贡献。
- `q_social`：该记忆对团队协作质量、接口对齐、上下文节省、冲突减少的贡献。

检索阶段不再只按语义相似度和单一 Q 值排序，而是引入 SWA-Retrieval：

```text
score = (1 - alpha) * similarity + alpha * ((1 - social_lambda) * q_private + social_lambda * q_social)
```

其中 `social_lambda` 是调度器动态下发的社会对齐系数。早期探索阶段偏低，优先专业能力；后期整合、冲突密集、token 紧张时偏高，优先协作规范。

更新阶段引入 LLM-MCA：把多智能体完整 rollout 轨迹交给一个冻结的 LLM Critic，让它输出各代理的社会贡献奖励，再把奖励回写到被检索/使用过的记忆条目中。

## 2. 已完成的初步准备

已在 `external/` 下拉取报告点名的两个上游仓库：

| 仓库 | 本地路径 | 分支 | 当前提交 | 上游地址 |
| --- | --- | --- | --- | --- |
| MemRL | `external/MemRL` | `main` | `d9de7b0` / 2026-05-02 | <https://github.com/MemTensor/MemRL> |
| MARTI | `external/MARTI` | `main` | `a2fe2c7` / 2026-04-14 | <https://github.com/TsinghuaC3I/MARTI> |

当前只做原样拉取，没有修改上游代码。建议后续不要直接在 `external/` 原地硬改，而是在本项目中建立 `s_memrl/` 包，通过 wrapper/adapter 方式逐步接入；等接口稳定后再决定是否维护 fork。

## 3. 上游框架调研结论

### 3.1 MemRL

官方 README 描述 MemRL 是通过 episodic memory 上的 runtime reinforcement learning 实现自进化代理；核心是 two-phase retrieval 与 Q-value update。它已经包含我们需要的大部分记忆基础设施：

- 主包：`external/MemRL/memrl`
- 记忆服务入口：`external/MemRL/memrl/service/memory_service.py`
- 价值感知检索与 Q 更新：`external/MemRL/memrl/service/value_driven.py`
- 配置入口：`external/MemRL/memrl/configs/config.py`
- benchmark runner：`external/MemRL/run/run_bcb.py`、`run_llb.py`、`run_alfworld.py`、`run_hle.py`

关键发现：

- 报告里提到的 `retrieval.py/rank_memories` 在当前仓库中不是实际主入口；实际排序逻辑在 `MemoryService.retrieve_query()` 和 `ValueAwareSelector.select()`。
- 当前 Q 值存放在 MemOS textual memory metadata 中，字段名是 `q_value`，不是独立数据库列。
- 当前已支持 `weight_sim`、`weight_q`、`q_floor`、`epsilon`、`topk` 等配置，可以较低成本改造成 `q_private/q_social/social_lambda`。
- MemRL 默认依赖 Python 3.10、MemoryOS、Qdrant local、SQLite、OpenAI-compatible LLM/embedding API。
- LLB 任务需要 Docker；BCB 相对更适合作为第一批轻量验证。

### 3.2 MARTI

MARTI README 描述它是 LLM 多智能体强化训练与推理框架，支持集中式多智能体交互、集中式 reward allocation，以及分布式单代理训练。MARTI-v2 进一步加入多智能体树搜索和 code generation 任务。

重要入口：

- workflow：`external/MARTI/marti/agent_workflows/`
- trainer：`external/MARTI/marti/trainer/`
- 多智能体 PPO：`external/MARTI/marti/trainer/multi_agent_ppotrainer.py`
- reward/credit assignment 文档：`external/MARTI/docs/3-Reward-And-Training.md`
- 轻量示例 reward：`external/MARTI/examples/python/reward_func.py`
- 轻量 agent 示例：`external/MARTI/examples/python/agent_func.py`

关键发现：

- MARTI 已经有“集中式交互 + 集中式奖励分配”的架构语义，和 LLM-MCA 很契合。
- 但 MARTI 的完整训练链路很重，README 明确写到典型训练需要多张 80G GPU；本机 RTX 4060 Laptop 8GB 不适合作为全量 MARTI RL 训练环境。
- 对本项目第一阶段而言，MARTI 更适合作为“多智能体 rollout/轨迹组织参考”或轻量 inference harness，而不是立刻启动大规模 PPO/GRPO 训练。
- 已确认本项目严格坚持“零参数更新”，且不进行 MARTI 式 RLHF/RL policy training。因此 MARTI 仅作为架构和论文设计参考，不接入 S-MemRL 工程主流程。

## 4. 本机环境探测

Windows 侧：

- OS：Windows 11 64-bit
- PowerShell：5.1
- Python：3.13.5
- conda：25.5.1
- Docker：28.4.0
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8GB VRAM
- NVIDIA driver：560.94，CUDA：12.6

WSL2 侧：

- 发行版：Ubuntu-22.04，WSL 2
- Python：3.10.12
- GPU：WSL 内可见 `nvidia-smi`
- Docker：WSL 内当前不可用，需要开启 Docker Desktop 的 WSL integration
- conda：WSL 内未检测到

环境变量：

- 未检测到 `OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`ANTHROPIC_API_KEY`、`DASHSCOPE_API_KEY`

结论：主实验建议放在 WSL2 Ubuntu 中执行。Windows 适合编辑、文档、轻量脚本；WSL2 适合 Python 3.10、Docker、Linux-only 依赖、后续可能的 CUDA/PyTorch 流程。

## 5. 推荐落地架构

第一阶段不要直接做“MemRL + MARTI 全量融合”，而是分三层推进：

| 层 | 模块 | 目标 |
| --- | --- | --- |
| 记忆层 | `s_memrl.memory` | 封装 MemRL 的 MemoryService，新增双 Q 值、层级权限、SWA 排序 |
| 协作层 | `s_memrl.orchestrator` | 组织多代理任务、记录每轮消息、动态计算 `social_lambda` |
| 评价层 | `s_memrl.credit` | 实现 LLM-MCA Critic，输出 `r_private/r_social` 并更新记忆 |

建议新增本项目自有目录：

```text
s_memrl/
  memory/
    schema.py
    social_selector.py
    memrl_adapter.py
  orchestrator/
    roles.py
    lambda_scheduler.py
    trajectory.py
  credit/
    llm_mca.py
    prompts.py
    parsers.py
  experiments/
    bcb_social/
    toy_collab/
docs/
  ...
```

这样可以先在小规模任务上验证机制，不被 MARTI 的重训练链路拖住。

## 6. 具体改造切入点

### 6.1 MemRL 改造

最小可行改造：

1. 扩展 metadata schema：
   - `q_private: float`
   - `q_social: float`
   - `agent_role: str`
   - `memory_tier: "PRIVATE" | "SHARED"`
   - `source_agent_id: str`
   - `social_tags: list[str]`

2. 改写排序：
   - 在 `retrieve_query()` 的候选 enrichment 处读取 `q_private/q_social`
   - 用 `social_lambda` 计算 composite utility
   - 保留相似度、Q floor、epsilon-greedy、top-k 机制

3. 改写更新：
   - 将当前 `QValueUpdater.update(memory_id, reward)` 扩展为 `update_social(memory_id, r_private, r_social)`
   - 使用同一 alpha 分别更新 `q_private` 和 `q_social`
   - 保留 `q_value` 兼容字段，初期可设为 composite 或 `q_private`

4. 增加权限过滤：
   - `SHARED` 对所有角色可见
   - `PRIVATE` 仅对相同 `agent_role` 或 ACL 列表可见
   - 第一版可在 Python 层过滤，后续再下推到 vector DB metadata filter

### 6.2 MARTI 接入

最小可行接入：

1. 先不动 trainer，只复用 workflow 概念。
2. 在轻量多代理流程中记录：
   - agent id / role
   - prompt
   - retrieved memory ids
   - response
   - tool call / verifier result
   - token usage
   - conflict markers
3. 在 reward 函数返回前调用 LLM-MCA Critic。
4. Critic 输出 JSON：

```json
{
  "Agent_Planner": {"r_private": 0.3, "r_social": 0.8},
  "Agent_Coder": {"r_private": 1.0, "r_social": -0.2}
}
```

5. 将 reward 写回 MemRL adapter，而不是训练 MARTI policy。

## 7. 第一批实验设计

### 7.1 Smoke Test：合成协作任务

目标：验证机制通路，而不是追求 benchmark 分数。

任务设计：

- 2-3 个代理：Planner、Coder、Reviewer
- 任务：生成一个小函数、补测试、修接口冲突
- 人为种入两类记忆：
  - 高 private / 低 social：能独立解决，但输出冗长、接口不统一
  - 中 private / 高 social：要求 JSON 接口、简洁交接、明确假设
- 对比不同 `social_lambda` 下检索出的记忆变化。

初步指标：

- 检索 Top-K 中高 social 记忆占比
- 任务是否完成
- 代理间冲突次数
- 总 token 消耗
- Critic 输出的 `r_social` 是否能按预期区分协作/不协作行为

### 7.2 MemRL-BCB Mini

目标：使用 MemRL 现有 BCB runner 验证单代理 MemRL 基线可以跑通。

准备动作：

- WSL2 中建立 Python 3.10 环境
- 安装 MemRL core + BCB 所需依赖
- 配置 OpenAI-compatible LLM 和 embedding endpoint
- 选择少量 BigCodeBench 样本，例如 5-20 条

产出：

- baseline：无记忆/原始 MemRL 的 pass rate、token、耗时
- S-MemRL 单代理退化版：`q_private/q_social` 但 `social_lambda=0`，确保不破坏原机制

### 7.3 Multi-Agent Toy + LLM-MCA

目标：验证多代理信用分配能闭环更新记忆。

准备动作：

- 使用 API 模型，不做本地训练
- 构造固定小任务集，至少 20 回合
- 保存每轮 trajectory JSONL

产出：

- `q_social` 随回合数变化曲线
- 高 `q_social` 协作协议被更多检索的证据
- 与固定 prompt baseline 比较 token/冲突/完成率

## 8. 环境准备建议

推荐主路径：WSL2 Ubuntu-22.04。

第一步：

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel setuptools
```

第二步，先只装 MemRL core，避免一次性拉爆依赖：

```bash
cd external/MemRL
pip install -e .
```

第三步，按实验逐步装依赖：

```bash
# BCB mini
pip install datasets pandas numpy pyyaml tqdm tiktoken tensorboard

# LLB / Docker 类任务后置
# 先开启 Docker Desktop -> Settings -> Resources -> WSL integration -> Ubuntu-22.04
```

MARTI 不建议在本机先跑完整训练。若需要跑 MARTI 示例，建议先只做 import/轻量 workflow 检查；完整 MARTI-v2/MARS2 训练需要多卡 80G 级别机器或远程服务器。

## 9. 近期工作拆解

| 阶段 | 目标 | 交付物 |
| --- | --- | --- |
| P0 | 项目骨架与配置 | `s_memrl/` 包、配置模板、trajectory schema |
| P1 | 双 Q 记忆原型 | `SocialMemoryAdapter`、SWA selector、单元测试 |
| P2 | Toy 多代理闭环 | 2-3 agent demo、LLM-MCA JSON critic、Q 值更新日志 |
| P3 | MemRL BCB mini 基线 | 原始 MemRL 可跑通、小样本结果表 |
| P4 | S-MemRL 对比实验 | lambda ablation、token/冲突/成功率指标 |
| P5 | Paper-ready packaging | 固化实验脚本、表格生成、失败案例分析、复现实验说明 |

## 10. 风险与注意事项

- 当前已明确不接入 MARTI runtime，只做 memory RL，不训练 LLM policy。
- LLM-MCA 的评价稳定性会影响 `q_social`，需要固定 prompt、JSON schema、重试和裁剪规则。
- API 成本可能成为主要约束，尤其是 Critic 需要读完整轨迹。
- Windows 原生环境不适合跑 ALFWorld/LLB/MARTI 重依赖；路径、Docker、SQLite/Qdrant local 都更建议在 WSL2 下处理。
- 本机 8GB VRAM 不适合本地跑 7B/8B 多智能体训练，可用于小模型推理或纯 API 实验。
- MemRL 当前依赖 Python 3.10 更稳；Windows 当前 Python 3.13 不建议作为实验解释器。

## 11. 已澄清与仍需确认的问题

已澄清：

- 项目最终目标是论文实验。
- 严格不训练、不微调、不更新任何 LLM policy 参数。
- MARTI 只做参考，不接入流程。
- LLM 使用 OpenAI-compatible endpoint：`https://az.gptplus5.com/v1`，默认模型 `gpt-4o`。
- API key 只通过环境变量配置，不写入仓库。
- 第一版不兼容中文，所有任务和 prompt 默认英文。
- `q_social` 解释权重由工程侧先固定，详见 [S-MemRL_工程实施指南.md](./S-MemRL_工程实施指南.md)。

仍需确认：

1. 第一批论文实验主场景是 toy/code collaboration，还是更偏开放式写作/研究协作？
2. 是否允许使用 BigCodeBench 抽样作为 code collaboration 的外部数据来源？
3. 论文实验期望规模：30、50、100 还是更多任务？

## 12. 参考链接

- MemRL GitHub：<https://github.com/MemTensor/MemRL>
- MemRL paper：<https://arxiv.org/abs/2601.03192>
- MARTI GitHub：<https://github.com/TsinghuaC3I/MARTI>
- MARTI OpenReview：<https://openreview.net/forum?id=E7jZqo0A50>
- MARTI-v2 / MARS2：<https://arxiv.org/abs/2602.07848>
- LLM-MCA：<http://iconlab.negarmehr.com/LLM-MCA/>
- Socially-Weighted Alignment：<https://arxiv.org/html/2602.14471v1>
