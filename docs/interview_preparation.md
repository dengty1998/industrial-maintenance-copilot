# Schneider Electric 面试准备手册

## A. 90-second English introduction

> I built Industrial Maintenance Copilot with Codex as a learning prototype for pump maintenance. An engineer can ask what to investigate when a simulated pump reports high vibration. The system can read the current operating snapshot, look up maintenance history, and retrieve relevant passages from synthetic manuals.
>
> I used SiliconFlow for chat, embeddings, and reranking. An explicit LangGraph StateGraph lets DeepSeek decide which read-only tools to call. The graph enforces a tool budget, collects evidence, and pauses for human review before publishing an assessment. For manual search, I retrieve five vector candidates and rerank up to three. Every cited passage links back to a source in the current run.
>
> In a nine-query evaluation, reranking raised MRR at three from 0.926 to 1.000, with no change in recall at three. Average latency increased from about 71 to 284 milliseconds.
>
> In a run I shared for review, the model described 67 degrees Celsius as within a 40-to-65-degree simulated range. Codex added a deterministic comparison and a regression test. The prototype uses synthetic data and publishes advice only after review. My contribution was defining the scope, running the system, and using the failures to improve its design.

约 200 词，可按 90 秒练习。面试中用 *I built it with Codex* 说明协作方式，涉及实现时按事实使用 *Codex implemented* 或 *I tested and reviewed*。

## B. 中文架构讲解

**入口与状态。** CLI 将自然语言问题送进 `begin_turn`。新一轮重置工具结果、错误、计数和草稿，同时保留近期用户消息与获批上下文。线程 ID 标识会话，运行 ID 标识一次问题并关联本轮节点、工具和人工审核。批准之后继续询问“这台泵”，模型可以利用前文理解指代，本轮仍需收集相应证据。

**模型与工具。** LangChain 把三个只读工具的名称、描述和参数 schema 绑定给 DeepSeek。模型返回原生 tool calls，图验证调用协议和预算，通过条件边交给 `ToolNode`。返回的 `ToolMessage` 带对应调用 ID。图收集结果后回到模型，允许同一批调用多个工具，也允许看完一批再决定下一批。CLI 限制图递归，业务上再限制 3 个工具轮次和累计 6 次调用。

**手册取证。** Markdown 先按章节分段，再切成约 500 字符的片段，长章节保留约 80 字符重叠。文档和问题使用同一嵌入模型。余弦相似度召回最多 5 条，门槛默认 0.50。启用重排时，Qwen Reranker 在相同候选中选最多 3 条，响应的索引映射到原片段元数据。重排请求失败时保留过滤后的向量顺序，并记录 `fallback`。

**草稿与审核。** 可调工具的模型只收到手册查询状态和数量，手册原文交给不绑定工具的草稿调用。模型选证据 ID，代码附上原文，用 Pydantic 校验结构和引用。模型草稿与代码计算的温度、振动比较分别呈现。找到未知设备时结束该轮诊断。无效草稿重试后仍失败、有可用证据时，可以提交证据汇总，明确未形成有效诊断。审核用 `interrupt()` 暂停，CLI 在同线程用 `Command(resume=...)` 恢复，批准发布评估，拒绝结束本轮。进程重启后内存状态清空。

**一次故障如何驱动改进。** 用户实际跑出的草稿同时引用了 67 °C 和 40–65 °C，却声称观测值在范围内。引用校验通过，只能证明原文存在。后来把有明确证据的范围比较交给代码，得到 `above`；同时提醒工程师确认记录测点和稳态条件是否可比。此前综合题也出现过草稿校验失败。面试时可以分别讲清楚这两类故障，前者是推断错误，后者是应用拒绝无效输出。

## C. 模块说明

| 模块 | 职责与值得解释的实现 |
|---|---|
| `app/__init__.py` | Python 包标记，支持 `python -m app.cli` 启动。 |
| `app/config.py` | 读取 `.env` 与进程变量，后者优先；校验 HTTPS 端点和检索阈值，配置表示隐藏 API 密钥。 |
| `app/llm.py` | 建立 DeepSeek 聊天客户端；构造草稿提示、接收 JSON、针对校验错误提供一次修复机会。嵌入客户端在检索模块创建。 |
| `app/models.py` | 校验 ID、查询、评估结构和原文证据。以 `ReferenceCheck` 表示程序的数值比较结果，并构造受控的证据汇总。 |
| `app/knowledge_base.py` | 读取 Markdown、切块、生成嵌入、维护内存向量索引和门槛，保留来源元数据及两个阶段的分数。 |
| `app/reranker.py` | 调用 SiliconFlow `/rerank`，校验条数、索引、重复项和有限分数。检索层负责失败回退。 |
| `app/tools.py` | 注册三个只读工具。固定读取合成数据，区分未知设备、无维修记录、无相关手册和检索不可用。 |
| `app/graph.py` | 定义状态、节点、条件边、工具预算、线程检查点、证据收集、参考检查和审核恢复。 |
| `app/cli.py` | 接收问题与审核输入，驱动图的事件流，显示工具、结构化评估和实际引用的手册章节。 |
| `app/tracing.py` | 把筛选后的节点和工具元数据写入本地 JSONL。保存运行 ID、状态和错误，省略提示词、正文和凭据。 |
| `app/evaluation.py` | 对九条标注检索问题做配对评估，计算 Recall@3、MRR@3、首条来源准确率和平均耗时。端到端 Agent 另由测试及真实演示验证。 |
| `scripts/check_provider.py` | 独立检查聊天、嵌入、重排、原生工具调用及 LangChain 适配。检查向量维度、工具名、参数和调用 ID。 |
| `data/`、`tests/` | 合成手册、工况、维修记录、检索标注集和离线回归用例。 |

## D. 20 个常见面试问题与答案

1. **这个项目解决什么问题，你做了哪部分？** 它帮助维护工程师从手册、工况和历史中收集证据，形成待审核建议。我提出需求、决定阶段范围、运行真实场景并核对输出，Codex 生成和修改代码及测试。全程使用模拟泵数据。
2. **LLM 在架构中承担什么职责？** DeepSeek 解释用户问题、选择取证工具并组织草稿。工具读数、参考范围比较、结构检查和发布权限由应用代码控制。
3. **Function Calling 的调用链是什么？** 应用提供工具描述与参数 schema。模型返回结构化调用名、参数和调用 ID。应用校验并执行，结果以匹配 ID 的工具消息回传。模型在普通文本里说“我已调用”不会触发执行。
4. **为什么要做 embeddings，为什么文档与问题用同一模型？** 嵌入把文本转为可比较的向量，让不同措辞也有机会找到同一主题。使用同一模型与向量维度，才能让相似度比较有一致的空间。项目通过诊断检查实际返回维度。
5. **为什么切块，500 和 80 有什么依据？** 切块缩小检索粒度，优先保留章节边界；重叠为跨边界信息保留一些上下文。500 和 80 是起始配置，项目未做参数消融。章节和片段 ID 用于回溯。
6. **向量搜索和相似度阈值做了什么？** 用余弦相似度找最多五条，剔除低于 0.50 的候选。这个门槛用当前模型、手册与小样本校准。余弦分数不是故障概率，切换模型需要重测。
7. **RAG 在应用里从哪里开始，到哪里结束？** 从问题检索手册片段开始，经重排、证据收集，将资料提供给草稿生成器。设备状态和维修历史是独立的结构化证据来源，最终和手册片段一起进入草稿。
8. **为什么做第二阶段重排？** 向量召回快速缩小范围，重排比较查询和候选文本并调整顺序。它只能在已有候选里工作。超时或坏响应会记录回退，保留筛选后的原始顺序。
9. **Agent 是什么，为什么这里需要它？** 模型可以根据问题和已有结果决定接下来查手册、读状态、查历史还是结束取证。程序维护预算和允许的路径。如果业务输入和步骤永远固定，确定性工作流就足够。
10. **LangChain 和 LangGraph 各自做什么？** LangChain 提供模型、消息、工具、文本切分、向量库等接口。LangGraph 管理有循环、条件分支、状态检查点和暂停恢复的执行过程。
11. **State、Node、Conditional Edge 具体是什么？** State 保存消息和中间数据，Node 读取状态并提交更新，Conditional Edge 从当前状态决定下一步。这里的工具分支检查模型返回的结构化调用和图的预算，草稿分支检查是否存在可审核结果。
12. **Memory 和 checkpointing 有何区别？** Memory 描述应用给模型使用的会话上下文，checkpointing 描述图如何存储状态和暂停位置。当前使用 `InMemorySaver` 按线程保存，重启后丢失。长期知识库检索属于独立路径。
13. **Human-in-the-loop 怎么验证？** 草稿校验后图用 `interrupt()` 暂停，CLI 显示待审内容。相同线程接收 `Command(resume=...)` 后，批准才发布。用户和 Codex 的真实运行分别验证过批准和拒绝；目前审批人身份与持久审计仍缺失。
14. **为什么用 Pydantic 和提示词式 JSON？** 对指定模型做的原生 JSON Schema 探针结果不稳定。现在模型选择证据 ID，程序附原文并验证 schema 和业务规则，失败可重试一次。这个机制约束应用接受的结果，生成过程中仍可能出现不合格 JSON。
15. **如何评价检索方案？** 在九条标注问题上对同一批向量候选做配对比较。Prompt 8 两组 Recall@3 均为 1.000，MRR@3 由 0.926 到 1.000，耗时约 71 到 284 ms。该结果衡量检索，不衡量故障定位准确性。
16. **如何定位一次运行慢或失败？** 按 `run_id` 查 JSONL，区分模型节点、单次工具耗时、回退与审核状态。真实手册题出现过三次检索，日志可用片段 ID 检查后续调用是否新增证据。缺失 token 字段表示服务未提供计数。
17. **怎么处理提示注入？** 工具规划只看手册状态和命中数量，正文交给未绑定工具的草稿调用。白名单和参数校验独立限制工具。离线测试验证模拟注入无法执行工具，真实模型的文本生成仍可能受恶意正文影响。
18. **如何处理 hallucinations？** 让代码核验来源、附原文并计算已实现的数值比较。用户实测 67 °C 被误说成在 40–65 °C 内，说明引用正确也可能判断错误。程序现在计算范围关系，人审仍需确认测点、工况和故障假设。
19. **为什么单 Agent 和内存存储就够了？** 单一维护任务只有三种只读能力，额外 Agent 会增加模型调用、状态协调与排错成本。内存部署简单，代价是重启后会话和待审状态消失，也不适合多副本部署。
20. **生产环境的首要变化是什么？** 先使用受控资产与手册元数据、明确单位和工况，扩大评测并建立只读权限。再加入持久检查点、审核身份、审计和监控。当前原型无真实设备集成、生产部署或设备控制。

## E. 六组技术比较

| 比较 | 各自解决的问题 | 项目选择及代价 |
|---|---|---|
| Vector Search 与 Reranking | 向量索引从全库找候选；重排用原问题重新判断候选顺序。 | 组合使用。重排改善实测首个命中的顺序，同时增加一次网络调用和约 213 ms 平均耗时。 |
| RAG 与 Fine-tuning | RAG 在请求时提供可更新、可引用的知识；微调通过训练改变模型行为或领域表现。 | 手册需要明确出处，采用 RAG。检索遗漏及上下文质量会影响回答，项目未训练或微调模型。 |
| Agent 与传统工作流 | Agent 能按上下文动态选择工具；传统工作流按预设规则走分支。 | 取证开放，执行、预算和发布审核固定。混合设计需要额外处理模型错误与非确定性。 |
| LangChain 与 LangGraph | 一个提供模型、工具和检索接口，一个调度状态图与执行过程。 | 两者互补。图的循环、审核与条件分支明确可见，代码量高于简单顺序调用。 |
| Single-Agent 与 Multi-Agent | 单 Agent 在一个任务上下文中决策；多 Agent 可以按角色拆分工作，也需要协调核验。 | 单 Agent 已能覆盖三类数据源，降低调用与调试成本。只有实际验证不同角色能提升质量时才考虑拆分。 |
| In-memory 与 Durable Persistence | 内存检查点服务于当前进程；持久检查点可支持重启恢复、共享后端和留存策略。 | 本地演示采用内存。生产化需要选择持久后端，并明确访问控制、保留和删除策略。 |

## F. 向生产工业 AI 演进

1. **先验证数据与权限。** 试点以只读连接接入批准的手册、资产台账、维护系统和工况历史库。记录资产绑定、单位、时间戳、测点及数据质量，区分稳态、启动和不同负载。
2. **建立确定性核验。** 用经工程师批准的阈值及适用工况校验超限、趋势和单位换算，把模型的故障解释独立显示。扩大评估覆盖无关查询、未知设备、恶意文档、错误引用和工况反例，分开度量检索、答案与审核结果。
3. **补齐运维与审核。** 管理密钥和出站域名，限制每个岗位可读资产，建立持久检查点、身份绑定的审批、可复核的日志、并发与超时控制。真实环境前先用历史回放或影子模式验证。
4. **逐步扩展只读场景。** 先验证维护人员节省的查证时间、证据引用质量和误导率，达到验收线再扩展资产类型。现场控制继续由经过独立安全验证的系统和授权流程负责。

历史实现、用户反馈和验证证据见 [AI 辅助开发日志](ai_development_log.md) 与 [技术审查](technical-review.md)。
