# S-MemRL 阶段性总结与导师讨论稿

更新日期：2026-05-10

## 1. 一句话结论

当前项目已经把 S-MemRL 接入到原版 MemRL 的 BigCodeBench 流程中，并跑通了真实 API、真实 BigCodeBench、真实记忆写入、真实检索、真实 Q 更新和多智能体协作轨迹记录。

但是，当前 20 题实验结果没有显示出最终 pass@1 提升：`no_memory`、`shared_retrieval`、`role_retrieval` 最终都是 `12/20 = 0.60`，且通过/失败的是同一批题。因此这组结果更适合作为“工程链路和观测指标已经打通”的 sanity result，而不能作为“方法有效提升性能”的论文证据。

这并不等价于方法已经被否定。更准确地说：当前实现只验证了 S-MemRL 的第一层桥接机制，还没有充分实现或放大 S-MemRL 理论中最可能产生增益的部分。

## 2. 方法思想：从 MemRL 到 S-MemRL

原版 MemRL 的核心思想是：

1. LLM agent 在任务运行中产生 trajectory。
2. 任务结束后，将 trajectory 总结成可复用的高阶经验。
3. 后续任务通过检索相关经验，把经验注入 prompt。
4. 被检索和使用的 memory 根据任务成败更新 Q 值。
5. 随着任务轮次增加，memory store 学到哪些经验更有用。

S-MemRL 的扩展目标不是训练 LLM 参数，也不是 RLHF/PPO/GRPO，而是对“外部记忆的效用”做 prompt-only runtime RL。我们希望把单一的任务成功效用拆成两类：

```text
q_private: 这条 memory 是否帮助任务本身成功
q_social: 这条 memory 是否帮助多智能体协作更顺畅
```

其中 `q_private` 更接近原版 MemRL 的任务奖励，`q_social` 则来自 LLM-MCA critic 对多智能体轨迹的评估。当前使用的社会效用维度包括：

- interface alignment
- context efficiency
- constructive coordination
- downstream usability
- role discipline
- risk containment

直觉上，S-MemRL 想回答的问题是：

> 在多智能体系统里，一条经验不只应该因为“让我自己做对题”而被记住，也应该因为“让团队更容易协作、交接、修复和验证”而被记住。

因此检索时不只看语义相似度，也不只看任务成功 Q，而是看：

```text
utility = (1 - social_lambda) * q_private + social_lambda * q_social
score = w_sim * similarity + w_q * utility
```

当协作压力更高、需要更多交接或审查时，可以提高 `social_lambda`，让高社会效用经验更容易被检索。

## 3. 当前工程实现到什么程度

当前项目已经从早期自研 toy pipeline 迁移到原版 MemRL 仓库上进行改造，主要原因是避免重复造轮子，并复用 MemRL 已有的 benchmark、memory、Q update 和 BigCodeBench 评测逻辑。

当前代码结构上的关键点：

- `vendor/memrl` 是以 squashed subtree 形式引入的 MemRL 源码，避免 nested git repo 问题。
- `vendor/memrl/run/run_social_bcb.py` 是 S-MemRL BigCodeBench 入口。
- `vendor/memrl/memrl/run/social_bcb_runner.py` 在 MemRL 的 BCB runner 上替换生成过程。
- 原版单 agent 生成被改成：

```text
Planner -> Coder -> Reviewer -> final code
```

每个任务会产生：

- final code，供 BigCodeBench 官方评测逻辑抽取和执行；
- multi-agent trace，包含 Planner/Coder/Reviewer 的输出；
- social credit，由 LLM critic 对每个角色评分；
- retrieval trace，记录是否检索 memory、检索模式、角色检索详情；
- dual-Q update，记录被检索 memory 的 `q_private/q_social` 更新。

当前支持三种实验变体：

| Variant | 含义 |
| --- | --- |
| `no_memory` | `retrieve_k=0`，不检索、不注入 memory，也不对 retrieved memory 做 Q update |
| `shared_retrieval` | 任务级共享检索，所有角色看到同一份 memory context |
| `role_retrieval` | Planner/Coder/Reviewer 各自构造 role-specific query，并记录 role trace |

需要特别说明的是：当前 `role_retrieval` 还不是完整的“角色私有记忆池”。它目前是：

```text
role-specific query + role-specific trace + shared memory store + unified selected memory update
```

也就是说，Planner/Coder/Reviewer 会用不同 query 检索，但底层 memory pool 还是同一个，最终 Q update 也仍然落在统一 memory item 上。

## 4. 当前真实实验结果

最新完成的真实实验：

- Benchmark: BigCodeBench
- Task count: 20
- Task ids: `BigCodeBench/1` 到 `BigCodeBench/20`
- Model: `gpt-5`
- Epochs: 2
- Variants: `no_memory`, `shared_retrieval`, `role_retrieval`
- Output: `/home/ykz/smemrl-results/memrl_bcb_ablation_20task_robust_20260510_111254`

结果：

| Variant | Epoch 1 pass@1 | Epoch 2 pass@1 | Final pass |
| --- | ---: | ---: | ---: |
| `no_memory` | `0.50` | `0.60` | `12/20` |
| `shared_retrieval` | `0.55` | `0.60` | `12/20` |
| `role_retrieval` | `0.60` | `0.60` | `12/20` |

运行健康状况：

- 没有 401/429。
- 没有最终 API timeout 污染。
- 没有 dependency error。
- 最终失败类型都是 `wrong_answer`。
- `shared_retrieval` epoch 2 确实发生了 `20` 次 selected memory 和 `20` 次 dual-Q update。
- `role_retrieval` epoch 2 确实记录了 Planner/Coder/Reviewer role-specific retrieval trace。

最关键的现象：

三组最终通过的是完全同一批题：

```text
PASS: BigCodeBench/1-5, 9, 11, 14, 16, 18-20
FAIL: BigCodeBench/6-8, 10, 12-13, 15, 17
```

这说明 memory 机制虽然在运行，但没有改变最终任务边界。

## 5. 这是否说明方法没效果

我的判断是：目前不能说“方法没效果”，但可以说“当前实现还没有展示出效果”。

原因有四个。

第一，当前实验规模太小。20 题、2 epoch、单一连续 task slice，统计上很弱。更重要的是 BigCodeBench 前 20 题存在类型连续性，某些任务天然容易或困难，模型能力本身可能决定了结果，memory 很难改变。

第二，当前 `role_retrieval` 还不是完整 S-MemRL。真正有新意的角色私有/共享记忆、角色间 memory promotion、role-specific q_social 聚合，目前还没有完全实现。现在更像是“role-aware retrieval trace”，不是“role-scoped social memory system”。

第三，当前 memory 干预强度偏弱。`retrieve_k=1`，且 memory context 对 Planner/Coder/Reviewer 的行为影响未必足够强。对于代码生成，模型本身很强时，单条自然语言经验可能不会明显改变最终代码。

第四，当前 q_social 评价的是协作质量，而最终指标只看代码 pass@1。如果 social memory 主要改善交接清晰度、减少冗余、提高 reviewer 可用性，但没有引入真正的 repair loop，那么它可能提升了过程质量，却不会反映在最终 pass@1。

因此这次实验更像告诉我们：

> 现在的工程链路是通的，但当前 S-MemRL 信号还没有足够强地进入“能修正代码答案”的关键路径。

## 6. 当前实现与论文目标之间的缺口

如果论文要主张“multi-agent memory RL improves task performance”，当前还缺：

1. 更强的 memory intervention。
2. 更明确的 train/test transfer 设置。
3. 角色私有 memory pool。
4. 从 social credit 到实际行为改变的机制证明。
5. 对 q_social 是否可靠的人工审计。

如果论文主张改成“social utility-aware memory changes collaboration behavior”，当前缺：

1. 协作指标的主结果表。
2. 任务成功率之外的过程指标，比如 token、接口违反、reviewer 修复质量、handoff consistency。
3. q_social 曲线和检索偏移曲线。
4. case study，展示高 q_social memory 被优先检索后，agent 输出更可用。

这两个论文方向不同。前者更硬，但风险更高；后者更贴合 S-MemRL 的独特性，但需要设计更好的协作指标。

## 7. 我认为最值得和导师讨论的方向

### 7.1 不要只押 BigCodeBench pass@1

BigCodeBench pass@1 是硬指标，但它可能不是 S-MemRL 最容易体现优势的地方。对于强模型 `gpt-5`，很多题是模型一次生成能力决定的；memory 只有在“可迁移经验正好命中错误模式”时才会改变结果。

建议保留 BigCodeBench，但把它定位为：

- real benchmark sanity；
- secondary performance result；
- case analysis source。

主实验可以增加一个更能体现多智能体协作的 benchmark 或任务集。

### 7.2 加入 reviewer repair loop

当前流程是：

```text
Planner -> Coder -> Reviewer -> final code
```

但 Reviewer 很多时候只是“确认或轻微改写”，没有真正形成闭环。更有力的流程应该是：

```text
Planner -> Coder -> Reviewer -> Coder Repair -> final code
```

或者：

```text
Planner -> Coder -> Unit-test feedback -> Reviewer diagnosis -> Coder Repair
```

这样 q_social 高的 reviewer memory 才可能真正影响最终 pass@1。

### 7.3 实现真正的 role-private/shared memory

当前 role retrieval 还没有 memory pool 隔离。更完整的 S-MemRL 应该让 memory item 至少有：

```text
owner_role: planner/coder/reviewer/global
tier: private/shared
q_private_by_role
q_social_by_role
```

检索规则：

- Planner 默认只能看到 Planner private + shared。
- Coder 默认只能看到 Coder private + shared。
- Reviewer 默认只能看到 Reviewer private + shared。
- 高 q_social、多次访问的 private memory 可以 promotion 到 shared。
- 低 q_social 或导致冲突的 shared memory 可以 demotion。

这会让 S-MemRL 和普通 MemRL 拉开差异。

### 7.4 做 train/test transfer，而不是同一批题多轮跑

同一批题多 epoch 容易被质疑 runtime memorization。虽然我们暂时可以按原版 MemRL 方式做，但论文最终最好有：

```text
train tasks: build/update memory
test tasks: freeze memory, only retrieve
```

如果 S-MemRL 在 held-out test 上改善协作过程或成功率，可信度会高很多。

### 7.5 增加机制性实验

除了真实 benchmark，应补一个 synthetic / controlled experiment：

- 人工构造 memories，其中有些 q_private 高但 q_social 低，有些 q_private 中等但 q_social 高。
- 控制 `social_lambda`。
- 验证高 lambda 时系统确实更偏向检索高 q_social memory。
- 验证 private/shared visibility 不泄露。

这类实验不一定证明任务成功率，但能证明建模机制是成立的。

## 8. 下一阶段建议路线

我建议下一阶段不要急着继续盲跑更多 BigCodeBench，而是先做一个“小而完整”的 S-MemRL v2：

1. 实现 role-private/shared memory visibility。
2. 实现 promotion/demotion 规则。
3. 加入 reviewer repair loop。
4. 把 `retrieve_k` 从 1 做 ablation：`1/3/5`。
5. 增加 train/test split：train 写 memory，test 冻结 memory。
6. 增加过程指标：
   - interface violation count
   - reviewer actionable feedback rate
   - repair success rate
   - average social score
   - token cost
   - retrieved memory q_social average
7. 再跑 50 题或多 split。

理想的论文结果表不应只有 pass@1，而应类似：

| Method | Pass@1 | Repair success | Interface violations | Avg social score | Token cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| No Memory | ... | ... | ... | ... | ... |
| MemRL Shared Q | ... | ... | ... | ... | ... |
| S-MemRL Shared | ... | ... | ... | ... | ... |
| S-MemRL Role-private | ... | ... | ... | ... | ... |

这样即使 pass@1 提升有限，也可能在协作质量、修复率、接口一致性上形成论文说法。

## 9. 当前阶段可向导师汇报的客观表述

可以这样汇报：

> 我们已经完成了从设计文档到 MemRL 原版 pipeline 的初步迁移。当前系统复用了 MemRL 的 BigCodeBench、memory write、retrieval、Q update 和 snapshot 机制，并把单智能体生成替换成 Planner/Coder/Reviewer 多智能体流程。系统可以记录 multi-agent trajectory，调用 LLM critic 生成 per-role social credit，并将被检索 memory 的 q_private/q_social 写回。
>
> 在 20 个 BigCodeBench 任务、2 epoch、gpt-5 的真实实验中，no-memory、shared retrieval 和 role retrieval 三个变体最终都达到 12/20。日志显示实验健康，检索和 dual-Q 更新确实发生，但当前 memory 没有改变最终通过题集合。因此这组实验验证了工程闭环和观测链路，但还不能证明性能提升。
>
> 我们认为主要原因是当前 role retrieval 还不是完整角色私有记忆池，memory 干预强度较弱，且当前流程没有 reviewer repair loop，使 social utility 很难进入最终答案修正路径。下一步建议转向 role-private/shared memory、repair loop、train/test transfer 和过程指标，以更直接地验证 S-MemRL 的核心假设。

## 10. 我的个人判断

我不认为这个方向现在应该放弃。相反，这次结果暴露了一个很重要的问题：如果只是把 MemRL 的 memory 检索塞进多智能体 prompt，哪怕加了 q_social，可能确实不够。

S-MemRL 真正可能成立的地方，不是“多一个 social score 就能让 BigCodeBench pass@1 变高”，而是：

- 角色之间的经验应该分化；
- 高社会效用经验应该更容易跨角色共享；
- 低社会效用经验应该被限制传播；
- reviewer 的社会效用应该通过 repair loop 进入最终代码；
- social memory 应该先改善协作过程，再间接改善任务结果。

所以，我建议把当前版本视为 S-MemRL v1 bridge，而不是最终算法。下一版应该更大胆地把“multi-agent social memory”做实，否则它会退化成“MemRL + 多角色 prompt wrapper”，创新点和效果都会偏弱。
