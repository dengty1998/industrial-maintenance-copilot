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
- `search_manual(query)` 返回带稳定 ID、手册名、章节和摘录的片段。预先按章节用 `RecursiveCharacterTextSplitter` 切块，启动时用指定 embedding 模型建 `InMemoryVectorStore`。请求时向量召回最多 8 条，再由 reranker 选 3 条，数量为可调初值。用响应索引映射原候选及其元数据。关闭重排或重排失败时保留向量顺序，并记录原因。向量阶段失败时标记手册证据不可用。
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

通过本地编辑器在 `.env` 填写 `LLM_API_KEY`，其余五项可沿用模板。也可以通过运行环境注入配置，同名进程变量优先于文件值。模板中的密钥留空，离线验证无需真实密钥。`RERANK_ENABLED` 接受 `true`、`false`、`1` 和 `0`。配置加载不访问网络，密钥从配置对象的文本表示中省略。真实 API 调用阶段会校验密钥是否已配置。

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

本阶段交付 `config.py` 和其余模块的占位文件。`data/manuals` 和 `data/mock` 分别预留给合成手册与设备数据，`tests/unit` 和 `tests/integration` 分别预留给单元与集成测试，`scripts` 和 `docs` 预留给验证脚本和补充文档。

## 实施顺序与验收

| 阶段 | 交付与验证 |
|---|---|
| 0 需求与设计 | 评审本文件及 AGENTS.md。 |
| 1 项目骨架与配置 | 包和目录、Python 3.11 环境、依赖版本、配置加载和虚拟环境指南。 |
| 后续服务接入 | 客户端和最小探针。验证四种真实调用及工具结果回传，并以离线测试覆盖超时和鉴权错误。 |
| 2 数据与检索 | 增加合成手册、状态与历史，完成三工具及 RAG。验证稳定引用、向量召回、重排索引映射和可观测降级。 |
| 3 Agent 工作流 | 完成工具循环、结构化校验、线程记忆、审核和 CLI。验证多工具、追问、线程隔离、批准与拒绝、预算耗尽和非法引用。 |
| 4 评估与演示 | 交付评估集、执行脚本、结构化追踪及演示步骤。以带相关章节标签的固定问集报告 Recall@3 和 MRR@3，比较同一候选集的向量排序与重排。报告工具覆盖、结构校验、引用有效性、人工审核路径及失败案例。 |

评估集覆盖综合诊断、单工具查询、跨轮追问、未知资产、证据不足及提示注入。综合诊断检查工具覆盖和证据事实，允许工具调用次序与回答措辞变化。离线回归与真实服务评估单独报告。真实服务运行需本地配置密钥并显式启用，记录实际通过、失败和跳过项。

每阶段结束后提交实现说明、关键决策、实际测试结果和遗留问题，等待批准再进入下一阶段。
