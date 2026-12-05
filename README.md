# Industrial Maintenance Copilot

**设计草案，待评审。** 本项目是面向 Schneider Electric Energy Tech Accelerator 面试展示的个人学习原型。维护工程师可在本地 CLI 查询合成泵站数据。例如，询问 P-102 振动异常时，助手应结合手册章节、当前状态和维修历史，给出有出处的排查建议并标明信息缺口。原型只提供建议，所有工业数据均为合成数据。

## 需求评估

| 需求 | 验收方式 |
|---|---|
| 单 Agent 与三个只读工具 | 真实模型返回原生 tool calls。P-102 综合场景中执行手册、状态及维修历史查询，并用对应的工具响应继续模型交互。 |
| 两阶段检索 | 对合成手册切块并向量召回，然后对同一批候选重排。保存来源元数据，用标注问题比较重排前后的排名。 |
| 结构化答案 | Pydantic 校验摘要、证据引用、排查建议和信息缺口。引用只能指向本轮实际获得的证据。 |
| 会话与审核 | 同一线程可理解追问，另一线程无历史串扰。审核中断时只显示草稿，批准后发布，拒绝后结束本轮。 |
| 可观测与安全 | 可通过运行标识查看节点、工具、耗时、失败和降级。异常输入、伪造证据引用、文档内指令以及超出工具权限的请求有对应测试。 |

范围限于合成资产、手册和维修数据、本地交互、评估与追踪。真实设备接入与控制、多 Agent、GraphRAG、微调、多模态、复杂长期记忆、Web 前端、数据库和云部署均在范围之外。

## 架构与数据契约

```mermaid
flowchart TD
    Start([开始新一轮]) --> Agent[模型决定是否调用工具]
    Agent -->|原生工具调用且预算充足| Tools[校验并执行只读工具]
    Tools --> Agent
    Agent -->|完成或达到工具预算| Draft[生成并校验结构化草稿]
    Draft --> Review[人工审核并暂停]
    Review -->|批准| Publish[发布答案]
    Review -->|拒绝| End([结束本轮])
    Publish --> End
```

- 模型节点通过 `ChatOpenAI.bind_tools` 提供工具定义。执行节点逐个校验模型给出的工具名和参数，保留调用 ID，并将结果作为对应的工具消息返回。无效调用返回受控错误。硬性预算覆盖模型轮数和工具调用总数，耗尽后用现有证据生成草稿。路由只依据图状态及模型输出。
- 计划中的 `search_manual(query)` 会调用检索子系统，返回带稳定 ID、手册名、章节和摘录的片段。检索在启动时建 `InMemoryVectorStore`，查询时向量召回最多 5 条，再由 reranker 选最多 3 条。关闭重排或重排失败时返回原始向量结果。向量阶段失败会向调用方传播，供后续工具层报告手册证据不可用。
- `get_asset_status(asset_id)` 返回合成观测时间、运行状态及带单位的指标。`get_maintenance_history(asset_id)` 返回有日期和稳定记录 ID 的历史条目。未知资产与无历史分别表示。状态、历史与手册是独立来源，可以交叉支持排查建议。
- 图状态保存消息、当前轮证据、剩余预算和审核结果。对话历史按 `thread_id` 隔离并限制输入上下文长度。每轮重置工具预算和证据清单。线程级持久化按单个 CLI 进程内跨轮保存设计，重启后的恢复不在当前提案内。
- 同一模型在独立节点按明确提示词生成 JSON，由 Pydantic 校验字段和引用。结构修复最多重试一次，仍失败时显示受控错误并结束该轮。证据不足时明确记录缺口，不补造事实。每个有效草稿均经 `interrupt()` 暂停，同进程下用同一 `thread_id` 和 `Command(resume=...)` 提交批准或拒绝。审核节点可重入，恢复时无需重跑工具。
- 以本地结构化事件记录运行 ID、节点、工具、耗时、结果和降级原因。追踪默认省略原始消息、请求头和工具正文。出站调用仅由配置控制。工具输入无法指定目标 URL、文件路径或命令。网络错误与限流采用有限重试，鉴权失败直接报告。

## 配置与依赖

| 环境变量 | 拟定值 |
|---|---|
| `LLM_API_KEY` | 运行环境注入，三个服务共用 |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1` |
| `LLM_MODEL` | `deepseek-ai/DeepSeek-V3.2` |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` |
| `RERANK_MODEL` | `Qwen/Qwen3-Reranker-0.6B` |
| `RERANK_ENABLED` | `true` |
| `RETRIEVAL_MIN_SCORE` | `0.50` |

Python 3.11。运行依赖拟用 `langchain`、`langchain-openai`（聊天与嵌入适配）、`langchain-core`（工具、消息与内存向量库）、`langchain-text-splitters`、`langgraph`、`pydantic` 和 `requests`（重排 HTTP 请求）。开发依赖为 `pytest`。在第一阶段解析并记录经过验证的兼容版本。CLI、JSONL 与追踪使用标准库。

所选模型与接口以真实 API 验证为准。优先验证 Chat Completion、Embedding、Rerank、原生工具调用及工具结果回传后的第二次模型调用。重点确认指定模型的思考模式、消息格式与 LangChain 适配行为。结构化草稿采用提示词与本地校验，避免依赖供应商原生 JSON Schema 模式。若指定模型无法通过调用验收，记录响应与配置并提交评审。参考 [SiliconFlow 文本生成](https://docs.siliconflow.cn/docs/userguide/capabilities/text-generation)、[重排接口](https://docs.siliconflow.cn/docs/api/rerank-post) 和 [LangGraph Python Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)。

## 计划目录

```text
AGENTS.md
README.md
requirements.txt
.env.example
app/
  __init__.py
  config.py
  llm.py
  models.py
  knowledge_base.py
  reranker.py
  tools.py
  graph.py
  tracing.py
  evaluation.py
  cli.py
data/
  manuals/
  mock/
tests/
  unit/
  integration/
scripts/
docs/
```

### 开发环境

在仓库根目录用 PowerShell 执行。需要先安装 Python 3.11 并让 Windows Python Launcher 能找到它。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

直接调用虚拟环境的解释器即可。若希望在当前终端激活，可运行 `.\.venv\Scripts\Activate.ps1`。确认 `python --version` 显示 3.11.x。

通过本地编辑器在 `.env` 填写 `LLM_API_KEY`，其余配置可沿用模板。也可以通过运行环境注入配置，同名进程变量优先于文件值。模板中的密钥留空，离线验证无需真实密钥。`RERANK_ENABLED` 接受 `true`、`false`、`1` 和 `0`。配置加载不访问网络，密钥从配置对象的文本表示中省略。真实 API 调用阶段会校验密钥是否已配置。

### 模块职责

| 模块 | 职责 |
|---|---|
| `__init__.py` | 声明应用包。 |
| `config.py` | 通过 python-dotenv 读取项目根目录的配置文件，并合并进程环境。 |
| `llm.py` | 创建 SiliconFlow 的聊天和嵌入客户端。 |
| `models.py` | 定义工具结果、证据和结构化答案。 |
| `knowledge_base.py` | 加载手册、切块、建索引和执行向量召回。 |
| `reranker.py` | 调用 SiliconFlow 重排端点并映射候选索引。 |
| `tools.py` | 定义手册、设备状态和维修历史三个只读工具。 |
| `graph.py` | 定义状态、条件路由、线程检查点和人工审核。 |
| `tracing.py` | 记录结构化执行事件并控制敏感字段。 |
| `evaluation.py` | 执行检索与 Agent 评估并汇总指标。 |
| `cli.py` | 提供本地会话和审核交互。 |

配置、服务诊断、知识检索、只读工具、评估草稿校验、Agent 和 CLI 已实现。`data/manuals` 保存合成手册，`data/mock` 保存合成设备数据。

### SiliconFlow 能力诊断

在仓库根目录配置本地 `.env` 后运行：

```powershell
.\.venv\Scripts\python.exe -m scripts.check_provider
```

诊断使用已配置的模型和 HTTPS 基础 URL，以合成文本发送请求并输出六项 PASS/FAIL。重排作为必验能力独立检查，即使未来应用通过 `RERANK_ENABLED=false` 关闭重排。原生工具探针在默认模式未返回预期数量的结构化调用时，用同一模型尝试 `enable_thinking=false`。退出码 0 表示全部检查通过，1 表示有检查失败或被配置阻塞。表后会说明可判定的失败原因，服务端错误正文和凭据不会进入报告。缺少密钥时，各行显示 FAIL 并注明尚未执行网络检查。

### 手册检索与评估

加载器先按 Markdown 二级标题分段，再用 `RecursiveCharacterTextSplitter` 按约 500 字符切块，长章节相邻块最多重叠约 80 字符。整份手册可能同时谈规格、润滑和安全，按块索引可让查询匹配到具体段落，减少候选里的无关内容。重叠为跨边界的句子保留上下文。每块保留源文件、章节、设备类型、文档 ID 和块 ID。文档与查询共享同一个嵌入客户端和模型，维度由服务响应决定。

向量阶段取最多 5 条，只保留余弦相似度达到 `RETRIEVAL_MIN_SCORE` 的候选。默认门槛为 `0.50`，可配置范围为 `[-1, 1]`。没有合格候选时返回空列表，跳过重排。重排通过响应索引关联原始候选，保留其元数据与向量分数，并单独添加重排分数。关闭重排或重排失败时返回过滤后的向量结果，失败会记录告警。[SiliconFlow 重排接口](https://docs.siliconflow.cn/docs/api/rerank-post)

默认门槛基于当前模型和手册校准。9 条相关问题的标注片段中最低相似度约 0.622，5 条无关问题的最高候选分数约 0.394。启用门槛后，5 条无关问题均返回空结果，相关问集的 Recall@3、MRR@3 和首条来源准确率与下表一致。余弦相似度是排序信号，换模型或扩充语料后应重新校准。

配置密钥和 `RERANK_ENABLED=true` 后运行：

```powershell
.\.venv\Scripts\python.exe -m app.evaluation
```

使用同一批向量候选比较两种模式。Recall@3 衡量前 3 条覆盖了多少标注相关块，MRR@3 衡量首个相关块的排名，来源准确率检查首条所属文档是否在标注集合中。延迟为每查询平均值，包含查询嵌入与搜索，重排组另计重排请求。结果不包含建索引耗时。发生回退时，报告已完成的重排查询数并将重排指标标为 N/A。

一次真实 SiliconFlow 运行，9 条问题、3 份合成手册：

| 模式 | Recall@3 | MRR@3 | Top-1 来源准确率 | 平均耗时 |
|---|---:|---:|---:|---:|
| 向量检索 | 1.000 | 0.926 | 1.000 | 61.4 ms |
| 向量检索 + 重排 | 1.000 | 1.000 | 1.000 | 244.6 ms |

本次重排提升了首个相关块的排名，覆盖率和首条来源准确率持平，每查询平均增加约 183 ms。样本量和语料规模都很小，延迟还受网络与服务负载影响。重排只能在召回的候选内调整顺序。

## 实施顺序与验收

Prompt 8 的审查、回归用例与剩余限制见 [技术审查](docs/technical-review.md)。

### CLI 与本地追踪

启动交互会话：

```powershell
.\.venv\Scripts\python.exe -m app.cli --thread-id demo
```

输入自然语言维护问题。CLI 显示工具调用及状态，并在草稿和已批准评估下列出引用的手册、章节和片段 ID。输入 `approve`、`reject` 或 `/quit`。一次进程内可继续追问，重启后内存会话会清空。

默认向 `logs/execution.jsonl` 追加 UTF-8 记录，可用 `--trace-file` 指定位置。图节点记录运行 ID、UTC 时间、模型、耗时、审核与错误代码。每个工具另写一条结果事件，记录单次耗时、状态、手册文档 ID、片段 ID 和重排状态。重排状态包括 `applied`、`disabled`、`fallback`、`no_candidates` 与 `not_run`。模型提供 token 计数时记录相应字段。节点耗时按相邻的流事件估算，人工等待不计入恢复步骤。运行 ID 在暂停与恢复之间保持一致。

日志省略完整问题、提示词、工具参数、手册正文、评估正文、原始异常消息和密钥。默认目录已被 Git 忽略。文件不可写时 CLI 提示并继续会话。本地追踪无需 LangSmith 账户。

### 只读工具与评估草稿

- `build_tools(knowledge_base)` 加载固定的合成资料，返回三个 LangChain 工具。设备 ID 必须形如 `P-102`。合法但未登记的 ID 返回 `not_found`，已登记但没有历史的设备返回 `no_records`。
- 状态快照的压力读数是差压，单位为 kPa。振动用 mm/s RMS，温度用 °C，时间为固定的合成 UTC 观测时间。工具结果标记为模拟数据。
- 手册工具接受长度为 1–1000 字符的非空技术查询。未命中与检索失败分别返回 `no_relevant_knowledge` 和 `knowledge_unavailable`。工具参数不包含路径、命令或 SQL。
- 图通过 `ToolNode` 执行已注册的只读工具，按任务累计最多 6 次调用和 3 轮。文档只以标记为不可信的工具数据传递。生成草稿使用同一个模型的未绑定工具接口，拒绝包含工具调用的草稿。
- `generate_assessment()` 请求单个 JSON 对象。模型选择本轮来源 ID，应用附上取证时保存的原文，Pydantic 校验最终结构。推断保存在独立字段。模型输出无效时最多再请求一次。仍无法通过校验且已有证据时，展示标明失败原因的证据汇总，严重度未知、置信度为零，仍需人工审核。没有证据时，校验失败会结束本轮。提示词引导和本地验证可以拒绝无效输出，生成时的约束机制取决于供应商。

工具和草稿校验可通过 `python -m pytest -q` 在离线环境复测。

真实探针使用配置中的 DeepSeek-V3.2 和 `response_format=json_schema`。默认思考模式的响应未通过本地评估校验。关闭思考后，初次请求通过，复测仍有响应未通过。当前实现采用提示词生成加本地校验，并对有证据和无证据的合成用例实测通过。原生模式未通过稳定性验证。[SiliconFlow Chat Completion 接口](https://docs.siliconflow.cn/docs/api/chat-completions-post)

| 阶段 | 交付与验证 |
|---|---|
| 0 需求与设计 | 评审本文件及 AGENTS.md。 |
| 1 项目骨架与配置 | 包和目录、Python 3.11 环境、依赖版本、配置加载和虚拟环境指南。 |
| 后续服务接入 | 客户端和最小探针。验证四种真实调用及工具结果回传，并以离线测试覆盖超时和鉴权错误。 |
| 2 数据与检索 | 增加合成手册、状态与历史，完成三工具及 RAG。验证稳定引用、向量召回、重排索引映射和可观测降级。 |
| 3 Agent 工作流 | 已实现显式图、工具循环、线程记忆、审核与 CLI。详见 [Agent 演示](docs/agent-demo.md)。 |
| 4 评估与演示 | 交付评估集、执行脚本、结构化追踪及演示步骤。以带相关章节标签的固定问集报告 Recall@3 和 MRR@3，比较同一候选集的向量排序与重排。报告工具覆盖、结构校验、引用有效性、人工审核路径及失败案例。 |

评估集覆盖综合诊断、单工具查询、跨轮追问、未知资产、证据不足及提示注入。综合诊断检查工具覆盖和证据事实，允许工具调用次序与回答措辞变化。离线回归与真实服务评估单独报告。真实服务运行需本地配置密钥并显式启用，记录实际通过、失败和跳过项。

每阶段结束后提交实现说明、关键决策、实际测试结果和遗留问题，等待批准再进入下一阶段。
