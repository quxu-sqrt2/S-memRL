# 纯提示强化学习驱动的多智能体协作记忆机制：基于社会效用与MemRL架构的拓展设计
## 核心研究背景与问题解构
在大语言模型（LLM）驱动的自主智能体（Autonomous Agents）研究中，如何赋予智能体在部署后持续学习与自我进化的能力，一直是通向通用人工智能的核心瓶颈。传统的范式高度依赖于模型参数的微调（Fine-tuning）或持续的预训练，这不仅伴随着极高的计算成本和显存开销，更面临着深度学习领域中固有的灾难性遗忘（Catastrophic Forgetting）问题。为了在不改变底层模型权重的条件下实现代理的自我进化，近期的研究提出了MemRL（Memory Reinforcement Learning）架构。该架构将大模型的“静态推理能力”与外部的“动态情景记忆”进行了物理层面的解耦，将代理与记忆的交互形式化为马尔可夫决策过程（MDP），通过非参数化的强化学习算法（Non-parametric RL）在运行时（Runtime）更新记忆条目的预期效用（Q值），从而使代理能够通过环境反馈不断优化自身的检索策略，区分高价值策略与语义相似的无效噪声。

然而，随着系统任务复杂度的指数级上升，单一智能体已无法满足实际应用的需求，人工智能的部署范式正不可逆转地向多智能体系统（Multi-Agent Systems, MAS）演进。在多智能体协作场景（如多角色协同软件开发、复杂的学术研究协作、或多机器人路径规划）中，直接套用MemRL的单体效用更新机制会遭遇深刻的博弈论冲突。当多个代理共享环境上下文或计算资源时，基于个体目标（Private Objective）最大化的局部理性决策，往往会对其他代理或系统整体产生负外部性（Negative Externalities）。例如，在协作编程任务中，一个负责编写底层接口的代理可能会为了确保自身模块的独立完整性，而检索并生成带有高度冗余依赖的代码记忆，这虽然提升了其局部任务的单次成功率，却极大消耗了全局上下文窗口，并迫使下游的集成代理面临复杂的冲突解决困境。

当前针对多智能体协作优化的前沿研究（如2025年提出的MAGRPO，即多智能体组相对策略优化）大多依赖于中心化的多智能体强化学习（MARL）与梯度更新。这些方法要求在训练阶段同步更新多个代理的底层参数，不仅违背了轻量级部署和零参数更新的初衷，且在面对异构大模型组合时缺乏足够的灵活性。为了在保持大模型权重冻结的前提下，实现多智能体间的高效协作，必须对MemRL的非参数化记忆机制进行底层逻辑的拓展。

本报告提出一种具体的架构拓展方案：将MemRL中单一的“经验知识效用”拓展为包含“社会效用（Social Utility）”的多维价值评估体系，并引入社会加权对齐（Socially-Weighted Alignment, SWA）与基于LLM的多智能体信用分配（LLM-MCA），构建一个专为多智能体协作设计的非参数化记忆强化学习框架（Social-MemRL, 简称S-MemRL）。通过这一框架，代理能够在不更新任何网络权重的条件下，仅通过提示词（Prompt）和动态记忆管理，自发学习到诸如“主动让步”、“减少冗余通信”以及“提供建设性反馈”等高阶协作规范。

## 理论重构：从单体马尔可夫决策到多智能体博弈记忆
为了构建S-MemRL的理论基础，首先需要将MemRL的底层数学模型从单体环境拓展到多智能体博弈环境，并深刻剖析在这一转换过程中传统记忆机制为何会失效。

### MemRL的运行机制本质
MemRL的核心思想是将大模型视为一个冻结的推理引擎（Inference Engine），而将记忆库视为一个可学习的策略空间。其基础数据结构为“意图-经验-效用”（Intent-Experience-Utility）三元组：意图封装了用户查询的向量化特征；经验存储了具体的提示词模板、执行轨迹或反思；效用则是一个标量Q值，近似代表了复用该经验的预期回报。

在此结构上，MemRL采用双阶段检索机制（Two-Phase Retrieval）：第一阶段利用向量数据库进行语义层面的相似度召回（Similarity Recall），筛选出候选池；第二阶段则是一个价值感知选择（Value-Aware Selection）过程，通过相似度与Q值的加权打分（如 \(score =(1-\lambda) \cdot sim+\lambda \cdot \hat{Q}\)）进行重排序，最终提取出上下文注入到模型的系统提示词中。在任务完成后，环境提供一个标量奖励 \(r\)，系统使用蒙特卡洛法则或时序差分（TD）更新被调用记忆的Q值。

### 多智能体环境下的局部最优与社会效用缺失
当将上述机制平移至包含 \(n\) 个代理的协作网络时，环境的定义从马尔可夫决策过程（MDP）转变为部分可观察随机博弈（Partially Observable Stochastic Game, POSG）。在协作网络中，系统的整体产出不仅取决于各个代理独立任务的完成质量，更取决于它们之间的交互效率、接口对齐以及资源的合理分配。

在传统的MemRL中，奖励信号完全绑定于个体动作的直接结果。如果代理检索了一条能够解决其局部问题的记忆，该记忆的效用就会上升。然而，在协作博弈中，这种“贪婪”的记忆更新会导致严重的协调失效。2026年的社会加权对齐（SWA）研究表明，在共享资源的环境中，完全基于个体效用对齐的策略不可避免地会导致系统性拥堵或冲突，因为代理缺乏将负外部性内部化的动机。例如，一个代理可能会持续检索那些曾经在独立测试中成功，但在多代理联调时引发状态不一致的“专断型”提示词策略。

因此，多智能体协作记忆框架必须引入“社会效用（Social Utility）”这一新维度。社会效用不再衡量一个策略是否解决了当前子任务，而是衡量该策略是否促进了群体共识的达成、是否节约了共享的Token额度、以及是否为其他代理的后续推理提供了清晰的上下文支持。

表1详细对比了单智能体经验效用与多智能体社会效用在评估维度上的本质差异，这构成了S-MemRL架构设计的核心出发点。

| 评估维度 | 个体经验效用（Private Utility） | 多智能体社会效用（Social Utility） |
| :---- | :---- | :---- |
| **优化目标** | 局部子任务的准确率与通过率。 | 全局任务的完成度与代理间的协同效率。 |
| **记忆内容特征** | 领域特定的知识、算法逻辑、API调用方法。 | 通信协议的标准化、冲突解决的话术、角色边界的遵守。 |
| **外部性考量** | 无。仅关注自身输出的合法性。 | 强。关注自身输出对下游代理上下文解析的影响。 |
| **更新信号来源** | 局部环境执行器（如代码编译器的报错信息）。 | 全局反馈机制与多智能体交互轨迹的整体质量评估。 |

## S-MemRL 架构设计与核心机制
在明确了理论挑战后，本报告提出具体的S-MemRL（Social-MemRL）架构。该架构完全遵循纯提示（Prompt-only）与零参数更新的原则，通过革新记忆的数据模式、检索排序算法以及信用分配机制，实现协作策略的自我进化。

### 拓展的记忆数据结构：协作型四元组
为了支撑复杂的社会化评估，系统需要将原有的三元组拓展为更具表现力的四元组结构：**(Role/Intent, Collaborative Experience, Private Q, Social Q)**。

首先是**角色与意图（Role/Intent）的复合向量化**。在多智能体系统中，一个代理的决策不仅取决于面临的任务，还严格受限于其被分配的角色（如“架构师”、“测试员”或“批评者”）。因此，意图向量必须将当前局部观察状态与代理的系统角色提示词进行拼接后嵌入（Embedding），以确保检索出的记忆符合代理的社会分工边界。

其次是**协作经验（Collaborative Experience）的存储内容演变**。除了存储具体的代码或硬性知识，经验字段现在更侧重于记录社交行为模式。这包括代理如何在多轮对话中整合他人的意见、在面临逻辑分歧时如何提出建设性的妥协方案、以及如何压缩自己的输出以适应全局的上下文限制。

最关键的是**效用维度的分离**。我们将原本单一的Q值拆分为**个体效用（Private Q）**与**社会效用（Social Q）**。个体效用 \(\hat{Q}_{private}\) 记录了该经验对完成个体硬性指标的贡献；而社会效用 \(\hat{Q}_{social}\) 则专门量化了该经验在历史上对降低系统摩擦、促进全局收敛的价值。这种分离确保了代理既不会退化为无法完成任务的平庸协作者，也不会成为破坏系统稳定性的自私执行者。

### 动态分层记忆架构：隐私与共享的隔离
在多智能体网络中，如果所有代理共享一个无差别的记忆池，会导致严重的知识污染和权限混乱；如果每个代理完全维护隔离的本地记忆，则丧失了协作学习的意义。参考2025年提出的Collaborative Memory（多用户动态访问控制记忆）框架，S-MemRL引入了**分层协作记忆架构**。

系统维护两个物理或逻辑上隔离的记忆层：**私有记忆层（Private Memory）**和**共享情景记忆层（Shared Episodic Memory）**。私有层仅对特定角色或特定代理实例开放，存储那些 \(\hat{Q}_{private}\) 较高但 \(\hat{Q}_{social}\) 表现平平的基础操作经验，例如某种特定语言的语法错误修复记录。这保证了代理在专业领域的深度。

共享情景记忆层则作为全局的知识总线。当系统在运行过程中发现某条记忆不仅帮助代理完成了局部任务，还获得了极高的 \(\hat{Q}_{social}\) 评分（即被证明是一种极佳的团队协作范式），系统的主控程序会将该记忆的权限升级，推送到共享层。在后续的任务中，所有面临类似协作困境的代理都可以通过跨角色的语义匹配检索到这些优秀的社交协议（Social Protocols）。这种机制相当于在不改变模型权重的情况下，在整个智能体群落中实现了一种隐式的“文化传播”。

### 社会加权对齐的价值感知检索 (SWA-Retrieval)
在检索阶段，必须对MemRL的双阶段机制进行重构，引入基于2026年研究成果的**社会加权对齐（SWA）算法**。SWA理论指出，为了在拥挤的共享资源环境中达成均衡，代理的决策准则应当是其个人效用与社会福利的凸组合。

在S-MemRL的价值感知选择阶段，代理 \(i\) 在当前状态 \(s\) 下，对候选记忆 \(m\) 的综合评分公式被重新定义为：
\[score(s, m)=(1-\alpha) \cdot sim(Emb(s), Emb(m.intent))+\alpha \cdot U_{\lambda}(m)\]
其中，\(\alpha\) 控制语义相似度与历史效用的比重。而综合效用 \(U_{\lambda}(m)\) 则是新引入的核心组件：
\[U_{\lambda}(m)=(1-\lambda) \cdot \hat{Q}_{private}(m)+\lambda \cdot \hat{Q}_{social}(m)\]
这里的 \(\lambda \in [0,1]\) 被称为**社会对齐系数**。它并非一个静态的超参数，而是一个可以由系统协调器（Orchestrator）或当前上下文拥挤程度动态调节的旋钮。

机制的动态性体现在：当多智能体协作刚刚启动，各个代理处于独立探索其子任务的阶段时，环境资源相对宽裕，此时系统可以下发一个较小的 \(\lambda\) 值（例如 \(\lambda=0.2\)）。代理将优先依赖 \(\hat{Q}_{private}\) 检索专业的领域知识。然而，当任务推进到后期的整合阶段，代理之间开始密集交换信息，上下文窗口逼近极限，或者通信历史中检测到逻辑冲突时，系统可以动态将 \(\lambda\) 调高（例如 \(\lambda=0.8\) 或甚至根据理论临界值 \(\lambda^{*}=(n-\beta)/(n-1)\) 进行设定）。在这种高压状态下，代理将被强制过滤掉那些只顾自我表达的策略，转而优先检索出历史上具有极高 \(\hat{Q}_{social}\) 的经验（如采用极简的JSON通信格式、主动提供思维链的中间状态以便他人纠错等）。通过这种数学层面的插值干预，系统在无需重新训练大模型的情况下，优雅地实现了探索（局部解）与利用（社会规范）的动态平衡。

### 基于LLM的多智能体信用分配 (LLM-MCA)
记忆更新的核心在于获取准确的奖励信号。在单智能体中，任务成功即获得正向 \(r\)。但在多智能体协作中，系统通常只在所有步骤结束后获得一个全局的稀疏奖励 \(R_{global}\)（例如：最终生成的代码是否通过了所有单元测试，或最终的文章是否满足了人类的需求）。如何将这个迟滞的全局奖励合理地分配给各个代理在不同轮次采取的局部策略（尤其是它们检索使用的记忆），即所谓的**多智能体信用分配（Multi-Agent Credit Assignment）**难题。

传统基于深度学习的价值分解网络（如QMIX、VDN等算法）需要训练复杂的混合网络来将局部Q值映射到全局Q值，这显然不符合我们“不更新参数”的硬性约束。为了解决这一痛点，本报告采用2025年前沿的**LLM-MCA（Large Language Model Multi-agent Credit Assignment）**技术。

LLM-MCA的本质是将信用分配问题转化为一个自然语言模式识别与归因问题。在每一轮多智能体协作终止后，主控程序会收集所有代理的对话历史、动作序列以及工具调用的完整轨迹（Trajectory），并将其打包与全局奖励 \(R_{global}\) 一同输入给一个充当“中心化评论家（Centralized Critic）”的冻结大模型。

该Critic模型并非用于生成任务内容，而是专门针对系统的协作质量进行评估。通过精心设计的系统提示词，Critic会阅读整个交互历史，识别每个代理在推动全局共识中的实际贡献。例如，它能察觉到代理A虽然最终生成的代码有瑕疵，但其在中途主动放弃了冗长的错误路线并采纳了代理B的建议，从而节约了大量计算资源。基于这种高阶的语义理解，Critic生成一个包含各个代理社会贡献得分的结构化输出，直接转化为具体代理的社会奖励标量 \(r_{social}^i \in [-1,1]\)。

各个代理在接收到属于自己的 \(r_{social}^i\) 以及从本地验证器获得的局部任务奖励 \(r_{private}^i\) 后，分别利用蒙特卡洛（Monte Carlo）更新法则，对当前交互回合中调用过的记忆条目执行更新：
\[\hat{Q}_{private}(m_i) \leftarrow \hat{Q}_{private}(m_i)+\eta\left(r_{private}^i-\hat{Q}_{private}(m_i)\right)\]
\[\hat{Q}_{social}(m_i) \leftarrow \hat{Q}_{social}(m_i)+\eta\left(r_{social}^i-\hat{Q}_{social}(m_i)\right)\]
这种双轨更新机制确保了系统能够在纯上下文环境中，精准地将协作行为的长期价值沉淀到非参数化的向量数据库中。随着运行次数的增加，高质量的社交策略其社会效用将稳步上升，从而主导未来的系统交互。

## 核心算法执行流与交互时序
为了更清晰地展现S-MemRL在实际系统中的运转逻辑，我们将整个协作流程抽象为以下严格的执行阶段，这些阶段完全通过提示词管理和API调用实现。

1. **初始化与意图编码阶段**
系统接收到一项复杂的复合任务，主控规划器（Orchestrator）将任务分解，并实例化若干个具备明确角色定义的代理进程（如Agent_Writer, Agent_Reviewer, Agent_Coder）。在生成任何实际内容前，每个代理将其收到的上下文与自身角色指令拼接，通过Embedding模型转化为意图向量。

2. **SWA增强记忆检索阶段**
代理向底层的协作记忆数据库发起查询。数据库首先基于向量内积召回一批基础经验，随后系统总线根据当前的协作紧密程度，下发对应的社会对齐系数 \(\lambda\)。检索模块应用修改后的计分公式，对候选记忆进行重排序，剥离那些在当前 \(\lambda\) 设定下缺乏足够社会协同价值的条目，将排名最高的几条经验拼接到代理的System Prompt中。

3. **动作生成与协作反馈阶段**
各代理在强化后提示词的引导下进行思考（Thought）、行动（Action）与观测（Observation）的循环。在这一过程中，由于之前注入的记忆提示包含了高社会效用的历史反思，代理在生成内容时会自发地规避已知的通信死锁或冗余表达。交互产生的每一个文本块和系统调用记录都被严格写入全局状态日志中。

4. **LLM-MCA归因与持久化更新阶段**
当环境判定任务结束，全局状态日志被送入独立运行的LLM Critic。Critic结合任务的客观成功与否，通过自然语言推理输出各个代理的信用归因得分。各代理进程随后获取自身得分，完成对其检索记忆的Q值更新。同时，记忆系统后台将扫描更新后的数据库，若发现某些原属于Private层的记忆其 \(\hat{Q}_{social}\) 突破了预设阈值，便会自动修改其访问控制图谱，将其晋升为Shared记忆，供整个智能体集群未来复用。

## 针对现有开源框架的改造指南
为了将这一概念迅速转化为可执行的工程实践，本部分将明确指出应选择哪些前沿开源项目进行底层修改，并详细阐述代码级的改造切入点。

我们推荐以复旦大学或上海交大等团队开源的 **MemTensor/MemRL** 作为记忆管理的核心底座，同时结合清华大学开源的 **TsinghuaC3I/MARTI**（一个专为LLM多智能体强化学习设计的框架）作为协作工作流的调度引擎。MARTI 提供了天然的集中式奖励分发机制与多代理并行轨迹收集功能，完美契合了我们的需求。

### 数据层架构改造：重构MemoryService
原始的 MemRL 项目中，记忆库的底层数据结构仅仅支持单目标的效用记录。需要对 memrl/MemoryService 模块进行深入重构。

修改方案主要包括对记忆实体类（Entity Class）的扩展。必须在 SQLite 或相关的向量数据库（如 Chroma/Milvus）的建表语句中，将原有的单列 q_value 拆分为 q_private (FLOAT) 和 q_social (FLOAT) 两列。同时，必须新增访问控制列表（ACL）和元数据标签，加入 agent_role (VARCHAR) 记录记忆来源，以及 memory_tier (ENUM: 'PRIVATE', 'SHARED') 标识记忆的当前状态。

在向数据库写入新记忆时，必须初始化这两项Q值为系统基准值。而在提供查询接口时，必须在向量库的查询过滤器（Filter）中增加针对 memory_tier 和请求代理 agent_role 的匹配逻辑，以确保权限隔离的强制执行。

### 检索层重写：实现SWA混合打分算法
定位到 MemRL 代码库中负责阶段B排序的核心函数（通常位于 retrieval.py 内部的 rank_memories 方法）。原有的逻辑仅实现了简单的标量加权。需要将其修改为支持动态 \(\lambda\) 调度的社会化排序函数。

改造后的伪代码逻辑如下所示：
```python
def rank_memories_multi_agent(candidates, query_emb, alpha=0.5, social_lambda=0.5):
    # 接收来自主控程序的动态 social_lambda
    for mem in candidates:
        # 1. 计算语义相似度
        sim_score = compute_cosine_similarity(query_emb, mem.intent_emb)
        
        # 2. SWA核心逻辑：计算混合效用
        composite_utility = (1 - social_lambda) * mem.q_private + social_lambda * mem.q_social
        
        # 3. 计算最终排序得分
        mem.final_score = (1 - alpha) * sim_score + alpha * composite_utility
        
    # 根据 final_score 降序排列并返回 Top-K
    return sorted(candidates, key=lambda x: x.final_score, reverse=True)
```
在系统调度端，需要增加一个监控线程，实时分析当前交互轮数或各代理产生的Token消耗率。当检测到系统资源紧张或进入多方合并阶段时，通过总线接口动态调高传入上述函数的 social_lambda 值。

### 调度层集成：植入LLM-MCA评论家模型
在 MARTI 框架的交互循环结束处（即多智能体 Rollout 完毕，准备进行奖励计算的地方），我们需要拦截原有的基于启发式规则的奖励生成器，植入 LLM-MCA 模块。

这需要封装一个新的 API 调用端点。该端点将整个 Rollout 的文本轨迹进行压缩打包，并使用特定的系统提示词模板请求一个能力强大的推理模型（如 GPT-4o 或 DeepSeek-R1）。核心的提示词设计应包含明确的信用分配准则，迫使模型不只关注任务结果，更要关注社交属性：

> 你是一个专为多智能体系统设计的信用分配专家。
> 以下是代理团队执行协作任务的完整轨迹。该任务最终获得的全局奖励（成功度）为：{Global_Reward}。
> 【协作交互轨迹】：
> {Full_Trajectory_History}
> 【评估准则】：
> 你需要将全局奖励合理地分配给参与协作的各个代理。请深入分析各代理的交互质量：
> 1. 建设性与让步：代理是否在遇到逻辑死锁时主动调整了自己的输出以兼容其他代理的要求？（是则显著提高其社会效用得分）。
> 2. 信息冗余与超载：代理是否多次输出冗长、无关的思考过程，导致干扰了其他代理的上下文理解？（是则显著降低其社会效用得分）。
> 3. 接口对齐度：代理生成的代码或数据结构是否严格遵循了团队早前约定的规范？
> 【输出要求】：
> 请以纯JSON格式输出每个代理的社会效用奖励（范围从 -1.0 到 1.0）。不要输出任何额外的推理文本。
> 格式示例：{"Agent_Planner": 0.85, "Agent_Coder": -0.20,...}

解析出这一JSON对象后，将得分分别路由回对应的代理，通过调用 MemoryService.update_q_values(mem_id, r_private, r_social) 接口，使用蒙特卡洛公式完成非参数化的数据库更新。

## 深层系统影响与未来展望
通过在纯提示和检索层面实现SWA与LLM-MCA的结合，S-MemRL架构将在不触碰模型底层权重的约束下，引发一系列极具价值的二阶系统效应。

表2展示了引入社会效用机制后，多智能体网络在关键指标上的预期转变。

| 系统特性 | 传统单体MemRL扩展至MAS | S-MemRL (引入社会效用与分层结构) |
| :---- | :---- | :---- |
| **知识复用模式** | 局部经验的高频复用，容易导致“隧道视野”，即代理过度坚持历史成功路径。 | 动态平衡局部专业性与全局协议。高社会效用记忆主导协作关键节点的交互。 |
| **冲突解决能力** | 弱。各代理分别检索自身最优解，在接口或逻辑上极易发生持续性的对抗与死锁。 | 强。通过LLM-MCA的负向反馈，导致冲突的强硬策略其社会Q值衰减，系统自发倾向于检索具有兼容性和妥协性的历史策略。 |
| **抗幻觉与级联信任风险** | 风险高。边缘代理的局部幻觉策略若由于单次偶然成功获得高Q值，会被频繁使用并污染全局状态。 | 风险低。缺乏全局协同意义的幻觉输出会被LLM-Critic识别并施加负奖励。分层架构阻止了低社会效用记忆向共享层扩散。 |
| **探索与利用的维度** | 仅限于对任务解空间的探索。 | 增加了对“社交协议”的探索。通过动态调节\(\lambda\)，在创新性推理与保守的规范遵循之间平滑切换。 |

首先，这一架构促成了从“孤立语义匹配”到“社会规范编码”的深刻范式转移。在多智能体系统中，通信协议和意图对齐往往比输出单行精确代码更具决定性。具有高社会效用的记忆，本质上是群落中非参数化的文化基因（Memes）。通过强化学习的自然选择，多智能体网络会自动淘汰那些导致争吵或上下文超载的自私策略，最终使系统的交互方式向一种高效的机器共识语言收敛。这种现象在无参数更新的设定下能够发生，完全得益于价值感知检索机制的底层数学约束。

其次，S-MemRL提供了一种内生的防御级联信任（Cascading Trust）失效的机制。在协作网络中，一个边缘代理的微小幻觉或越权指令极易被核心代理吸收并放大，导致全盘崩溃。在S-MemRL中，任何引起下游代理推理混乱的输出，都会在LLM-MCA的全局盘点中被追溯，并被赋予极低的 \(r_{social}\)。这使得产生该输出的记忆条目的 \(\hat{Q}_{social}\) 迅速崩塌。因此，即使该记忆在后续任务中与当前查询的余弦相似度极高，也会在SWA混合打分阶段被无情过滤。这种由历史博弈结果驱动的信用过滤机制，相当于为多智能体系统构建了基于经验的免疫屏障。

总而言之，面对大语言模型向复杂的协作性多智能体网络演进的技术浪潮，传统的参数微调方法在算力成本、灾难性遗忘以及信用分配的灵活性上均显现出难以逾越的局限。本报告创新性提出的 S-MemRL 架构，深刻把握了“局部理性不等同于全局有效”的协作本质。通过将记忆评估维度从个体的任务经验拓宽至融合社会效用的多维评价体系，并巧妙利用基于大模型的多智能体信用分配替代传统的梯度反向传播网络，该架构成功地将社会加权对齐思想无缝融入了检索增强的纯提示系统中。这种方法不仅以极低的工程成本赋予了智能体群落自我纠错和规范演进的能力，更为构建安全、高效且具备终身学习属性的下一代分布式人工智能生态系统，提供了一套逻辑严密、可立即部署的非参数化解决方案。

## 引用的著作
1. memRL.pdf
2. MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory, 访问时间为 五月 7, 2026, https://arxiv.org/html/2601.03192v1
3. Language Model Agents in 2025:. Society Mind Revisited | by iSolutions - Medium, 访问时间为 五月 7, 2026, https://isolutions.medium.com/2025-897ec15c9c42
4. Socially-Weighted Alignment: A Game-Theoretic Framework for Multi-Agent LLM Systems, 访问时间为 五月 7, 2026, https://arxiv.org/html/2602.14471v1
5. (PDF) Socially-Weighted Alignment: A Game-Theoretic Framework for Multi-Agent LLM Systems - ResearchGate, 访问时间为 五月 7, 2026, https://www.researchgate.net/publication/400855590_Socially-Weighted_Alignment_A_Game-Theoretic_Framework_for_Multi-Agent_LLM_Systems
6. LLM Collaboration With Multi-Agent Reinforcement Learning - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2508.04652v1
7. LLM Collaboration with Multi-Agent Reinforcement Learning - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2508.04652v3
8. Learning Decentralized LLM Collaboration with Multi-Agent Actor Critic - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2601.21971v4
9. MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory, 访问时间为 五月 7, 2026, https://www.emergentmind.com/papers/2601.03192
10. Bridging Gaps Between Metrics and Social Outcomes in Multi-Stakeholder Machine Learning - eScholarship.org, 访问时间为 五月 7, 2026, https://escholarship.org/uc/item/0j2412mc
11. Publications - Stanford CoCoLab, 访问时间为 五月 7, 2026, https://cocolab.stanford.edu/publications
12. LLM-enabled Social Agents - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2605.02335v1
13. Memory in LLM-based Multi-agent Systems: Mechanisms, Challenges, and Collective Intelligence - TechRxiv, 访问时间为 五月 7, 2026, https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.176539617.79044553/v1?download=true
14. Collaborative Reasoner: Self-improving Social Agents with Synthetic Conversations | Research - AI at Meta, 访问时间为 五月 7, 2026, https://ai.meta.com/research/publications/collaborative-reasoner-self-improving-social-agents-with-synthetic-conversations/
15. Memory in LLM-based Multi-agent Systems: Mechanisms, Challenges, and Collective Intelligence - TechRxiv, 访问时间为 五月 7, 2026, https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.176539617.79044553/v1
16. Multi-User Memory Sharing in LLM Agents with Dynamic Access Control - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2505.18271v1
17. (PDF) Memory in LLM-based Multi-agent Systems: Mechanisms, Challenges, and Collective Intelligence - ResearchGate, 访问时间为 五月 7, 2026 https://www.researchgate.net/publication/398392208_Memory_in_LLM-based_Multi-agent_Systems_Mechanisms_Challenges_and_Collective_Intelligence
18. Game Theory Meets Large Language Models: A Systematic Survey | Request PDF, 访问时间为 五月 7, 2026, https://www.researchgate.net/publication/395684622_Game_Theory_Meets_Large_Language_Models_A_Systematic_Survey
19. From Reasoning to Agentic: Credit Assignment in Reinforcement Learning for Large Language Models - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2604.09459v1
20. Leveraging Large Language Models for Effective and Explainable Multi-Agent Credit Assignment - ICON Lab, 访问时间为 五月 7, 2026, http://iconlab.negarmehr.com/LLM-MCA/
21. Leveraging Large Language Models for Effective and Explainable Multi-Agent Credit Assignment - ResearchGate, 访问时间为 五月 7, 2026, https://www.researchgate.net/publication/389315646_Leveraging_Large_Language_Models_for_Effective_and_Explainable_Multi-Agent_Credit_Assignment
22. Paper: “MEMRL: SELF-EVOLVING AGENTS VIA RUNTIME REINFORCEMENT LEARNING ON EPISODIC MEMORY” Open-Source Code - GitHub, 访问时间为 五月 7, 2026, https://github.com/MemTensor/MemRL
23. TsinghuaC3I/MARTI: A Framework for LLM-based Multi-Agent Reinforced Training and Inference - GitHub, 访问时间为 五月 7, 2026, https://github.com/TsinghuaC3I/MARTI
24. MARTI/docs/1-Overview-Of-MARTI.md at main · TsinghuaC3I/MARTI - GitHub, 访问时间为 五月 7, 2026 https://github.com/TsinghuaC3I/MARTI/blob/main/docs/1-Overview-Of-MARTI.md
25. Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers, 访问时间为 五月 7, 2026, https://arxiv.org/html/2603.07670v1
26. Scaling Multi-agent Systems: A Smart Middleware for Improving Agent Interactions - arXiv, 访问时间为 五月 7, 2026, https://arxiv.org/html/2604.03430v1