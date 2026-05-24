# S-MemRL / MemRL 迁移说明

## 代码库布局决策

`external/MemRL` 是完整的上游 Git 代码库，被主 S-MemRL 代码库忽略。
直接在该目录下的修改不会体现在主代码库中。

为了让未来的 S-MemRL 变更便于提交，MemRL 已作为压缩后的 Git 子树导入至以下路径：

```text
vendor/memrl
```

此举避免了嵌套的 `.git` 目录，同时保留了与上游同步的路径。
未来针对 MemRL 基础的 S-MemRL 源码修改应在 `vendor/memrl` 下进行，
而非 `external/MemRL` 目录。

## 首次集成里程碑

首个里程碑保留了原始 MemRL 的 BigCodeBench 运行时学习流水线，仅替换了单智能体生成步骤。

复用自 MemRL 的内容：
- BigCodeBench 数据加载及训练/验证集划分逻辑
- 官方 BigCodeBench 数据清洗/评估辅助函数
- 通过 `MemoryService.retrieve_query` 实现的记忆检索
- 通过 `MemoryService.update_values` 实现的价值/Q 值更新
- 通过 `MemoryService.add_memories` 实现的记忆写入
- 训练阶段更新记忆；验证阶段冻结记忆
- 检查点保存及每轮 epoch 结果输出

新增的 S-MemRL 扩展：
- `vendor/memrl/memrl/run/social_bcb_runner.py`
- `vendor/memrl/run/run_social_bcb.py`

`SocialBCBRunner` 继承自原始的 `BCBRunner`，并通过轻量级多智能体推演流程覆盖了 `_generate_raw()` 方法：

```text
规划者（Planner）-> 编码者（Coder）-> 评审者（Reviewer）-> 编码者修复（Coder Repair）-> 最终代码
```

返回的原始响应以最终代码块开头，确保上游 BigCodeBench 的代码提取逻辑保持兼容。
完整的多智能体交互记录会附加在代码块之后，因此可供 MemRL 记忆构建器作为轨迹数据使用。

该交互记录现在包含两部分内容：
- `[S-MEMRL TRACE JSON]`：一个结构化的 JSON 对象，遵循 `s_memrl.social_bcb_trace.v1` 模式，包含智能体 ID、角色、阶段、各角色输出，以及最终代码是否可提取的标识。
- `[S-MEMRL TRACE TEXT]`：易读的规划者/编码者/评审者/编码者修复环节文本块，用于人工检查和记忆摘要生成。

评估器（critic）仅能看到该轨迹的有限内容：在调用 LLM-MCA 前，长任务提示、角色输出和最终代码预览会被截断。
这使得每个任务的社交信用评分更稳定，并减少补全内容被截断的情况。

## 当前版本特性

本版本是从 MemRL 到 S-MemRL 的首个过渡版本，具备以下特性：
- 多智能体推演流程已集成至 MemRL BCB 流水线中
- 记忆写入/更新/评估机制保持与上游兼容
- 社交运行器可在每个任务后调用现有的 S-MemRL LLM-MCA 评估器，并将各角色的社交信用写入 `social_credit.jsonl`
- 新生成的记忆新增 `q_axes_version`、`q_private` 和 `q_social` 元数据字段。`q_value` 字段仍保留以兼容原始 MemRL
- 社交 BCB 配置启用双 Q 值检索效用计算：
  `效用值 = (1 - 社交系数λ) * 私有Q值 + 社交系数λ * 社交Q值`。
  非社交型 MemRL 配置默认保持 `use_dual_q: false`
- 社交运行器默认针对规划者、编码者和评审者执行角色专属的记忆检索。每个角色获取独立的记忆上下文，且交互记录会记录各角色选中的记忆 ID
- 评审者现在生成修复反馈而非作为最终代码的编写者。编码者修复环节会接收规划者备注、原始代码和评审者反馈，然后生成最终代码块
- 原始 MemRL 的 `BCBRunner` 仍可用于基准测试运行

但本版本尚未实现完整的 S-MemRL 算法：
- 社交 BCB 运行器中规划者/编码者/评审者的检索已实现角色专属，但记忆可见性尚未按角色划分私有/共享范围
- 原始 MemRL 的 `q_value` 更新逻辑仍保留以确保兼容
- `q_private / q_social` 已存储在新记忆中，且可在 `rl_config.use_dual_q` 启用时用于检索
- LLM-MCA 生成的各角色社交信用会被记录并附加至样本/元数据中，被检索的记忆会对 `q_private/q_social` 执行指数移动平均（EMA）更新
- 被检索记忆的双 Q 值更新会在可用时使用角色检索信息：若某一记忆被一个或多个角色检索，其 `q_social` 奖励为这些角色社交信用的平均值。若角色检索被禁用，则运行器回退至任务级平均社交信用
- 记忆可见性尚未按角色划分私有/共享范围

## 后续里程碑

已完成的集成里程碑：
- WSL 环境下 `run_social_bcb.py` 基础验证
- 规划者/编码者/评审者角色专属检索
- 社交信用日志记录及被检索记忆的 `q_social` 更新
- 新增 `q_private` 和 `q_social` 元数据，同时保留 MemRL 的 `q_value`
- 双 Q 值检索评分机制：

```text
评分 = 相似度权重 * 相似度 + Q值权重 * ((1 - 社交系数λ) * 私有Q值 + 社交系数λ * 社交Q值)
```

待完成的里程碑：
1. 新增私有/共享记忆可见性规则及升级策略
2. 新增更全面的对比实验脚本，覆盖无记忆、共享检索、角色检索和双 Q 值等配置
3. 基于标准错误输出、生成代码和社交交互轨迹，新增任务失败类型分类

## 已完成的验证

在 WSL 环境中安装 MemRL 最小运行时依赖：

```bash
export UV_PROJECT_ENVIRONMENT=/home/ykz/.venvs/s-memrl
uv sync --extra dev --extra memrl
```

当前轻量级验证：

```bash
uv run pytest
```

验证结果：

```text
55 passed
```

新增单元测试验证 `SocialBCBRunner` 返回的评审者最终代码是否作为首个代码块，这是确保与上游 BigCodeBench 提取逻辑兼容的必要条件。

## 首次实际基础验证运行

命令格式（敏感信息仅通过环境变量传入）：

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

运行结果：

```text
BigCodeBench/1 train: 1/1 pass, pass@1 = 1.0
```

该基础验证运行完成了完整的过渡流程：
- 规划者/编码者/评审者 GPT-5 推演流程
- 上游 MemRL/BigCodeBench 逻辑提取最终代码
- 官方 BigCodeBench 评估流程
- LLM-MCA 社交信用记录至 `epoch*/train/social_credit.jsonl`
- 通过 `MemoryService.add_memories` 写入 MemRL 记忆
- 嵌入向量写入及基于本地 Qdrant 的记忆立方体创建
- 快照/本地缓存保存
- 修复启动器后验证 WSL 原生运行路径：
  - MemOS 用户数据库：`<运行目录>/runtime/memos_home/.memos/memos_users.db`
  - 活跃 MemRL 立方体：`<运行目录>/runtime/mem_cubes/...`
- 检查点快照：`<运行目录>/epoch*/snapshot/...` 及 `<运行目录>/snapshot/final/...`

后续针对 1 个任务、2 轮 epoch 且 `retrieve_k=1` 的实际验证运行确认了闭环流程：
epoch 2 检索到 epoch 1 的记忆，并在 `social_credit.jsonl` 中写入 `dual_q_updates`；
最终快照显示被检索记忆的 `q_private_visits=1`、`q_social_visits=1`，且 `q_axes_update_source=s_memrl_social_bcb_task`。

若需在保留社交推演流程的同时对比原始共享检索路径，可传入 `--disable_role_retrieval` 参数。

针对 1 个任务、2 轮 epoch 且 `retrieve_k=1` 的角色检索实际验证运行确认了新流程：
- epoch 2 日志记录 `retrieval_trace.mode = role_retrieve_query`
- 规划者、编码者和评审者各自在 `social_credit.jsonl` 中记录选中的记忆 ID
- 被检索记忆的更新来源标记为 `q_axes_update_source=s_memrl_social_bcb_role_task`

## 下一阶段：角色私有记忆

S-MemRL 运行器现在写入显式的记忆可见性元数据：
- 任务级记忆标记为 `s_memrl_memory_tier=shared` 且 `s_memrl_owner_role=global`
- 每个经过评估的多智能体交互轨迹还会通过 `s_memrl_role_memories` 生成规划者/编码者/评审者的角色私有记忆载荷
- `MemoryService.add_memories()` 会将这些载荷扩展为额外的私有记忆项，标记为 `s_memrl_memory_tier=private` 且所有者角色为 `planner`/`coder`/`reviewer`
- 角色检索会将请求的角色传入 `retrieve_query()`，因此某一角色可看到共享/全局记忆及自身私有记忆。共享检索不传入角色，因此无法看到角色私有记忆
- 检索流程会在应用角色可见性过滤前扩大相似度窗口的预筛选范围，避免当 `retrieve_k` 较小时，其他角色的私有记忆挤占目标角色的检索结果
- 当 `q_social` 在足够多的访问后保持高位时，双 Q 值更新可将私有记忆升级为共享记忆；当社交效用值降至降级阈值以下时，可将非全局共享记忆降级

这是角色私有/共享记忆边界的首个实现版本。为兼容 MemRL 及支持共享检索基准测试，仍保留了现有的全局任务记忆。

## 评审者修复循环

社交 BCB 推演流程现采用以下逻辑：

```text
规划者 -> 编码者 -> 评审者 -> 编码者修复 -> 最终代码
```

语义说明：
- `规划者`：提取任务约束条件及潜在的隐藏测试风险
- `编码者`：编写初始实现代码
- `评审者`：给出简洁且可执行的修复反馈，不应返回完整的替代解决方案
- `编码者修复`：应用评审反馈，返回带分隔符的最终 Python 代码

交互记录新增第四个智能体 ID `coder_repair`，角色为 `Coder`，阶段为 `repair`。
该角色会被纳入 LLM-MCA 社交信用分配及任务级平均 `q_social` 计算，而角色私有记忆的创建目前仍限定于规划者/编码者/评审者的所有者池。
修复环节使用编码者的记忆上下文，因此编码者的私有/共享记忆可同时影响初始实现和修复过程。

命令行控制项：
- `run_social_bcb.py --disable_repair_loop`：恢复之前评审者直接生成最终代码的行为
- `s_memrl.experiments.memrl_bcb_ablation.run --disable-repair-loop`：将该设置应用于所有对比实验变体

WSL 输出行为：
- 若 `run_social_bcb.py` 从 Windows 挂载路径（如 `/mnt/d/...`）启动且未显式指定 `--output_dir`，启动器会将结果写入 `/home/<用户>/smemrl-results` 目录
- 启动器还会将活跃的 MemOS 用户数据库、MemRL 立方体及本地 Qdrant 目录放置在当前运行的 `runtime/` 目录下。
  此举避免了实时记忆状态和快照存储在 drvfs 上
- 可通过 `S_MEMRL_OUTPUT_DIR=/某个/原生/路径` 覆盖默认共享路径，或在需要指定特定位置时传入 `--output_dir` 参数