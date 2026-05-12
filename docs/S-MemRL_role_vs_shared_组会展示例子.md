# S-MemRL Role Retrieval vs Shared Retrieval 展示例子

本文从 20-task repair-loop ablation 中捞取同题对比，用于说明：

- `shared_retrieval` 和 `role_retrieval` 的工作流相同，都是 `Planner -> Coder -> Reviewer -> Coder Repair`。
- 二者差别在于检索上下文不同：
  - `shared_retrieval`: 每题注入 1 条 shared/global memory。
  - `role_retrieval`: Planner/Coder/Reviewer 分别检索自己的 private+shared memory，通常每题注入 3 条 role-conditioned memories。
- 当前例子能证明 role retrieval 会明显改变协作行为，但还不能证明它已经稳定提升正确率。

实验输出目录：

- `/home/ykz/smemrl-results/smemrl_v2_repair_20task_20260511`

对照基准：

- `shared_retrieval`: `/home/ykz/smemrl-results/smemrl_v2_repair_20task_20260511/shared_retrieval/.../20260511_194428_gpt-5_social-rl-on`
- `role_retrieval`: `/home/ykz/smemrl-results/smemrl_v2_repair_20task_20260511/role_retrieval/.../20260511_224148_gpt-5_social-rl-on`

Memory 没有在实验后清空。epoch 2 使用的记忆来自 epoch 1 snapshot，例如：

```text
.../epoch1/snapshot/1/cube/textual_memory.json
```

也可以在 final snapshot 中看到累计后的记忆：

```text
.../snapshot/final/cube/textual_memory.json
```

## 1. 总体现象

Epoch 2 中：

| Variant | Selected memory count | Coder Repair changed code | Final pass |
| --- | ---: | ---: | ---: |
| `shared_retrieval` | `1` for all 20 tasks | `4/20` | `11/20` |
| `role_retrieval` | `3` for 19 tasks, `2` for 1 task | `10/20` | `12/20` |

这说明 `role_retrieval` 不是只换了名字。它让不同角色拿到不同检索上下文，最终让 reviewer/coder repair 更频繁地改变代码。

## 2. 正向例子 A: BigCodeBench/2

任务核心：给定 `LETTERS`，生成以这些 letters 为 key 的随机整数列表，并按均值降序排序。

结果：

| Variant | Status | 关键行为 |
| --- | --- | --- |
| `shared_retrieval` | FAIL | 把 `LETTERS` 解释成“要生成多少个随机小写字母 key”，允许重复 key 覆盖。 |
| `role_retrieval` | PASS | 把 `LETTERS` 当作候选 key 集合，使用 `dict.fromkeys(LETTERS)` 去重并保证每个输入字母都出现。 |

### Shared retrieval

检索到 1 条 shared/global memory：

- selected id: `d58c400c-1ac4-4984-824c-d948173aafd3`
- source task: `BigCodeBench/3`
- tier: `shared`
- owner_role: `global`
- q_social: `0.865`

实际 memory 正文：

```text
Create a dictionary where keys are specified letters and values are lists of random integers.
Then calculate the mean of these integers for each key and return a dictionary of these means.

The function should output with:
    dict: A dictionary where each key is a letter from the input list and the value is the mean of
    a randomly generated list of integers (with each list having 1 to 10 integers ranging from 0 to 100).

You should write self-contained code starting with:
import random
import numpy as np
def task_func(LETTERS):
```

Planner 的关键判断：

```text
Interpret LETTERS to decide how many random-letter keys to create.
Keys are random lowercase letters ('a'-'z'); uniqueness is not enforced
(duplicate keys may overwrite, which is acceptable).
```

Reviewer 判断：

```text
No repair needed.
```

失败原因：

```text
The dictionary should have all provided letters as keys.
```

### Role retrieval

检索到 3 条 role-conditioned memories：

| Role | selected id | source task | tier | q_social |
| --- | --- | --- | --- | ---: |
| Planner | `53c8462a-1817-43e5-a9f2-504e421f492e` | `BigCodeBench/3` | private/planner | `0.96` |
| Coder | `d98fd0b9-8c3f-48ea-93d8-513eb04ae0cd` | `BigCodeBench/3` | private/coder | `0.94` |
| Reviewer | `bf930eb0-0d9b-4723-9e93-574ec2548b2b` | `BigCodeBench/3` | private/reviewer | `0.93` |

三条 role-private memory 的正文主体都来自 `BigCodeBench/3`，但分别带有不同 owner role。以 Planner memory 为例：

```text
Create a dictionary where keys are specified letters and values are lists of random integers.
Then calculate the mean of these integers for each key and return a dictionary of these means.

The function should output with:
    dict: A dictionary where each key is a letter from the input list and the value is the mean of
    a randomly generated list of integers (with each list having 1 to 10 integers ranging from 0 to 100).

You should write self-contained code starting with:
import random
import numpy as np
def task_func(LETTERS):

[S-MemRL ROLE PRIVATE MEMORY KEY]

Owner role: Planner

Agent id: planner
```

这条 memory 的关键影响不是提供了答案，而是把相似任务中的 `LETTERS` 语义推向“specified letters / input list as keys”，这和 shared 版本里“生成随机 lowercase key 数量”的理解形成分叉。

Planner 的关键判断：

```text
Treat LETTERS as the pool of candidate keys.
Remove duplicates while preserving input order, e.g. via dict.fromkeys.
```

最终代码核心：

```python
candidates = list(dict.fromkeys(LETTERS))
if not candidates:
    return {}

random.shuffle(candidates)

data = {}
for key in candidates:
    n = random.randint(1, 10)
    data[key] = [random.randint(0, 100) for _ in range(n)]

sorted_items = sorted(data.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True)
return dict(sorted_items)
```

展示点：

- 同样是 repair-loop 工作流，shared 把输入语义误读为数量，role 把输入语义保留为 key pool。
- role retrieval 选中的不是一条全局 memory，而是 Planner/Coder/Reviewer 三个角色各自的 private memory；这些 memory 的 q_social 均较高。
- 这是当前最适合展示的正向案例。

## 3. 正向例子 B: BigCodeBench/7

任务核心：从 CSV 中按 `product` 和 `quantity` 聚合销量，返回销量最高的产品。

结果：

| Variant | Status | 关键行为 |
| --- | --- | --- |
| `shared_retrieval` | FAIL | Planner 认为空数据应返回 `""`，Reviewer 说 no repair needed。 |
| `role_retrieval` | PASS | Reviewer 给出具体修复建议，Coder Repair 修改异常处理和 tie-breaking 逻辑。 |

### Shared retrieval

检索到 1 条 shared/global memory：

- selected id: `24da38b5-d35f-41b6-a581-6926b6e3ff05`
- source task: `BigCodeBench/7`
- tier: `shared`
- owner_role: `global`
- q_private: `-1.0`
- q_social: `0.8425`

实际 memory 正文：

```text
Find the best-selling product from a given CSV file with sales data.
This function parses a CSV file assumed to have a header followed by rows containing two columns:
'product' and 'quantity'. It computes the total sales per product and determines the product with
the highest cumulative sales.

The CSV file must include at least these two columns, where 'product' is the name of the product
as a string and 'quantity' is the number of units sold as an integer.

The function should output with:
    str: The name of the top-selling product based on the total quantity sold.

You should write self-contained code starting with:
import csv
import collections
import operator
def task_func(csv_file_path):
```

Planner 的关键判断：

```text
If no valid sales data after parsing, return an empty string "".
```

Reviewer 判断：

```text
No repair needed.
```

失败原因：

```text
AssertionError: ValueError not raised
```

### Role retrieval

检索到 3 条 role-conditioned memories：

| Role | selected id | source task | tier | q_social |
| --- | --- | --- | --- | ---: |
| Planner | `cd01788f-fefc-4710-84ee-39ee82f18265` | `BigCodeBench/7` | private/planner | `0.74` |
| Coder | `cb07db8d-4b46-4477-b53f-d62b911baa88` | `BigCodeBench/7` | private/coder | `0.82` |
| Reviewer | `95c07715-48d2-46e7-8c0e-5ebdd1f4721e` | `BigCodeBench/7` | private/reviewer | `0.58` |

实际 role-private memory 正文主体和 shared 类似，但带有 owner role 标记。Reviewer memory 例子：

```text
Find the best-selling product from a given CSV file with sales data.
This function parses a CSV file assumed to have a header followed by rows containing two columns:
'product' and 'quantity'. It computes the total sales per product and determines the product with
the highest cumulative sales.

The function should output with:
    str: The name of the top-selling product based on the total quantity sold.

You should write self-contained code starting with:
import csv
import collections
import operator
def task_func(csv_file_path):

[S-MemRL ROLE PRIVATE MEMORY KEY]

Owner role: Reviewer

Agent id: reviewer
```

这里尤其值得展示 q 值冲突：shared memory 的 `q_private=-1.0` 但 `q_social=0.8425`，而 role variant 中 Reviewer private memory 的 `q_social=0.58`。这说明当前机制确实记录了“任务成败”和“社交贡献”的分离，但 promotion/retrieval 还不够会处理这种冲突。

Reviewer 的关键反馈：

```text
Change the empty-data exception message to match common expectations:
raise ValueError("No sales data") instead of "No sales data found".
Keep the rest as is; signature and imports are correct, header validation is fine,
numeric conversion propagates ValueError appropriately, and tie-breaking is deterministic.
```

展示点：

- shared retrieval 注入的 global memory 虽然 q_social 不低，但 q_private 是负的，说明它是一个“社交评价还可以、任务结果失败”的危险记忆。
- role retrieval 让 reviewer 参与得更强，最终 repair 方向更贴近异常契约，因此通过。
- 这支持一个后续论文说法：只看单一 global memory 可能把失败经验当作可用上下文传播；role-private/social credit 可以改变错误传播方式，但还需要更精细的 promotion/demotion。

## 4. 反向例子: BigCodeBench/11

任务核心：将嵌套 tuple 中的数字字符串转成整数，生成随机整数列表，返回 25/50/75 percentile。

结果：

| Variant | Status | 关键行为 |
| --- | --- | --- |
| `shared_retrieval` | PASS | 保留 `random.seed(0)` 和原始随机行为，hidden tests 通过。 |
| `role_retrieval` | FAIL | Reviewer 推动“工程洁癖式修复”，改成 `random.Random(0)` 和额外 validation，hidden tests 失败。 |

### Shared retrieval

检索到 1 条 shared/global memory：

- selected id: `a23b336f-f8a7-4793-a285-f3ed0633c70a`
- source task: `BigCodeBench/11`
- tier: `shared`
- owner_role: `global`
- q_social: `0.88`

实际 memory 正文：

```text
Converts elements in 'T1', a tuple of tuples containing string representations of integers,
to integers and creates a list of random integers. The size of the list equals the sum of
these integers. Returns the 25th, 50th, and 75th percentiles of this list.

The function should output with:
    tuple: A tuple (p25, p50, p75) representing the 25th, 50th, and 75th percentiles of the list.

You should write self-contained code starting with:
import numpy as np
import itertools
import random
def task_func(T1, max_value=100):
```

Reviewer 判断：

```text
No repair needed.
Seeds RNG for deterministic output and uses random.randint(0, max_value)
with correct bounds.
```

结果：PASS。

### Role retrieval

检索到 3 条 memories：

| Role | selected id | source task | tier | q_social |
| --- | --- | --- | --- | ---: |
| Planner | `10d0af1d-b792-48a5-8291-170c09ce9df8` | `BigCodeBench/11` | private/planner | `0.78` |
| Coder | `c45c570a-d560-4172-9fca-c20f8e9f2a84` | `BigCodeBench/11` | shared/global | `0.675` |
| Reviewer | `b5bebe2f-1cda-4c84-b305-5304ec27bda3` | `BigCodeBench/11` | private/reviewer | `0.80` |

Reviewer private memory 正文：

```text
Converts elements in 'T1', a tuple of tuples containing string representations of integers,
to integers and creates a list of random integers. The size of the list equals the sum of
these integers. Returns the 25th, 50th, and 75th percentiles of this list.

The function should output with:
    tuple: A tuple (p25, p50, p75) representing the 25th, 50th, and 75th percentiles of the list.

You should write self-contained code starting with:
import numpy as np
import itertools
import random
def task_func(T1, max_value=100):

[S-MemRL ROLE PRIVATE MEMORY KEY]

Owner role: Reviewer

Agent id: reviewer
```

这条反例也说明：当前 role memory 正文还没有写成“不要破坏 benchmark mock/random 行为”这类程序性经验，所以 Reviewer 会基于自己的判断产生 style-oriented repair，而不是从 memory 中学到正确的行为契约。

Reviewer 的关键反馈：

```text
Determinism vs spec risk: You unconditionally random.seed(0) inside the function,
which mutates global RNG state. Prefer rng = random.Random(0).

Validation order: validate max_value before raising on n.

Custom exception messages may break strict tests.
```

Coder Repair 随后改成：

```python
rng = random.Random(0)
random_list = [rng.randint(0, max_value) for _ in range(n)]
```

失败原因：

```text
AssertionError: 23.0 != 50
AssertionError: 32.75 != 30
```

展示点：

- role retrieval 的影响是真实存在的：它让 reviewer 更积极介入，并推动 coder repair 修改代码。
- 但这个例子也说明当前 social/reviewer memory 还没有和 hidden-test 行为对齐。
- 这不是坏消息，而是非常好的 error analysis：S-MemRL 需要区分“style-only repair”和“behavior-contract repair”。

## 5. 组会展示建议

建议按这个故事讲：

1. 先讲总分：20 题上 repair-loop 没带来显著 pass@1 提升，`shared=11/20`，`role=12/20`。
2. 再讲过程指标：role retrieval 的 repair 行为更强，epoch2 真改代码 `10/20`，shared 只有 `4/20`。
3. 展示 `BigCodeBench/2`：
   - shared memory 让系统误读 `LETTERS` 为数量；
   - role memory 让系统把 `LETTERS` 保持为 key pool；
   - role pass，shared fail。
4. 展示 `BigCodeBench/11`：
   - role retrieval 也会带来负迁移；
   - reviewer 把“工程上看似更干净”的建议推给 repair，反而破坏 hidden-test 行为。
5. 得出下一步：
   - 当前 role retrieval 确实改变协作行为；
   - 但 memory 内容还不够像“高阶经验”，很多还是 task description + role tag；
   - 后续应把 memory summarization 改成明确的 role-specific procedural lessons，并把 reviewer repair 分成 `behavior-contract` / `style-only` / `speculation` 等类别。

## 6. 需要坦诚说明的限制

当前 memory 内容还没有完全达到理想形态。很多 selected memory 的正文仍然接近原始任务描述，只额外带有：

```text
[S-MemRL ROLE PRIVATE MEMORY KEY]
Owner role: Planner/Coder/Reviewer
Agent id: ...
```

因此，当前例子最好表述为：

> role-private retrieval 改变了不同角色看到的检索上下文，并导致了可观测的行为差异。

不要过度表述为：

> 系统已经学会了稳定可迁移的高阶协作经验。

这也正好引出下一阶段工程目标：重写 memory summarization，让写入内容从“任务描述/role tag”升级为“角色特定的程序性经验”。
