# Industrial Maintenance Copilot

面向泵站维护的本地 AI 助手原型，也用于 Schneider Electric Energy Tech Accelerator 面试展示。模拟维护工程师可以用自然语言查询泵站手册、工况和维修历史，生成一份带出处、待人工审核的评估。所有设备数据均为合成数据，应用只有只读工具。

例如，工程师询问 P-102 振动升高时，系统可以查当前振动读数、历史联轴器维修以及手册中的模拟参考范围。评估分别展示证据、可能原因、建议检查和信息缺口。批准仅发布本次评估。

## 架构

```mermaid
flowchart TD
    Start([START]) --> Begin[初始化本轮] --> Agent[DeepSeek 选择工具]
    Agent -->|调用与预算有效| Tools[LangGraph ToolNode]
    Tools --> Status[设备工况与维修历史]
    Tools --> Manual[手册向量召回 Top 5]
    Manual --> Rank[可选重排 Top 3]
    Rank --> Collect[收集证据]
    Status --> Collect
    Collect --> Agent
    Agent -->|取证结束| Draft[生成并校验草稿]
    Agent -->|鉴权失败| End([END])
    Draft -->|有效草稿或证据汇总| Review[中断并等待审核]
    Draft -->|无可审核结果| End
    Review -->|批准发布或拒绝| End
```

手册按 Markdown 章节切分，再用 `RecursiveCharacterTextSplitter` 按约 500 字符切块，长章节保留约 80 字符重叠。片段包含来源、章节、设备类型和片段 ID。文档与问题使用同一嵌入模型。余弦相似度低于默认门槛 0.50 的候选被剔除。重排关闭或失败时保留过滤后的向量顺序。候选为空时跳过重排。

图使用原生工具调用，提供 `get_asset_status`、`get_maintenance_history` 和 `search_manual`。每轮最多 3 个工具轮次、累计 6 次调用。已查询到未知设备时结束该轮诊断。模型选择来源 ID，程序附上原始证据，再用 Pydantic 校验结构。具备本轮快照和指定手册参考章节时，程序计算模拟温度和振动与参考范围的关系。草稿重试后仍无效且已有证据时，提交明确标记的证据汇总供人工审核。

## 技术栈与模型

| 层 | 实现 |
|---|---|
| 运行环境 | Python 3.11、python-dotenv、Pydantic、pytest |
| 编排与检索 | LangChain、LangGraph StateGraph 与 InMemorySaver、InMemoryVectorStore、NumPy |
| 服务接入 | SiliconFlow、langchain-openai、HTTPX、Requests |
| 对话与工具调用 | `deepseek-ai/DeepSeek-V3.2` |
| 文档和查询嵌入 | `Qwen/Qwen3-Embedding-0.6B` |
| 可选文本重排 | `Qwen/Qwen3-Reranker-0.6B` |

DeepSeek 用于工具决策和草稿生成，草稿接口不绑定工具。Qwen Embedding 把文本映射到同一向量空间，Qwen Reranker 对召回的小批候选逐条打分。本地入口禁用外部 LangSmith 追踪。依赖版本见 [requirements.txt](requirements.txt)。

## 安装与配置

在仓库根目录执行以下 PowerShell 命令。先安装 Python 3.11，并确认 Windows Python Launcher 可以找到它。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

在本地 `.env` 填写 SiliconFlow 密钥，已经存在的文件无需重新复制。同名进程环境变量优先于文件值。

| 变量 | 默认值或用途 |
|---|---|
| `LLM_API_KEY` | 必填，模板留空，供三个服务共用 |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1`，要求 HTTPS，禁止在 URL 中嵌入凭据 |
| `LLM_MODEL` | `deepseek-ai/DeepSeek-V3.2` |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` |
| `RERANK_MODEL` | `Qwen/Qwen3-Reranker-0.6B` |
| `RERANK_ENABLED` | `true`，也接受 `false`、`1`、`0` |
| `RETRIEVAL_MIN_SCORE` | `0.50`，允许范围 `[-1, 1]` |

## 运行与演示

```powershell
.\.venv\Scripts\python.exe -m scripts.check_provider
.\.venv\Scripts\python.exe -m app.cli --thread-id demo --show-graph
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m app.evaluation
```

能力诊断、CLI 和检索评估需要真实 API。测试套件使用离线替身。检索对照评估需要启用重排。CLI 支持 `approve`、`reject`、`/quit`，并可用 `--trace-file` 设置 JSONL 路径，默认写入 `logs/execution.jsonl`。日志保存运行 ID、节点、工具状态、检索片段、耗时、错误代码和服务可用时的 token 计数。问题、正文及密钥不写入默认追踪。

可尝试以下问题：

- “What symptoms suggest bearing degradation in the simulated pump manual?”
- “What are P-102's current simulated temperature, vibration and differential pressure?”
- 接着问 “What maintenance was performed on the same pump?”
- “P-102 has elevated vibration. Use status, maintenance history and the manual to suggest checks.”

## 评估结果

Prompt 8 使用真实 SiliconFlow 对九条标注问题和三份合成手册做了配对评估。两组共享同一批向量候选。耗时是每查询平均值，不计建索引。

| 模式 | Recall@3 | MRR@3 | 首条来源准确率 | 平均耗时 |
|---|---:|---:|---:|---:|
| 向量检索 | 1.000 | 0.926 | 1.000 | 70.6 ms |
| 向量检索 + 重排 | 1.000 | 1.000 | 1.000 | 283.9 ms |

该次重排提升了首个相关片段的排名，覆盖率持平，每查询平均增加 213.3 ms。本轮文档编写前复跑离线套件，50 项通过。真实交互曾验证多工具、暂停、批准与拒绝，同时也出现过模型超时和草稿校验失败。检索指标只衡量证据检索。 [真实运行过程](docs/agent-demo.md) · [技术审查](docs/technical-review.md)

## 已知限制

- 数据是模拟的，参考范围只适用于所描述的训练工况。数值计算覆盖指定温度和振动范围，故障假设及工况可比性仍需人为判断。
- 会话和待审状态按线程保存在同一进程内，重启后清空。审批没有身份认证或持久审计。
- 九题评估集规模有限，0.50 门槛在当前模型和语料上用小样本校准。更换模型、扩充语料时需重新评估。
- 提示注入测试验证了离线工具权限与输出边界，真实生成模型的抗注入能力及复杂诊断稳定性仍待扩展评估。

[AI 辅助开发日志](docs/ai_development_log.md) · [面试准备手册](docs/interview_preparation.md)
