# LangGraph 维护助手演示

在仓库根目录配置 SiliconFlow 后运行：

```powershell
.\.venv\Scripts\python.exe -m app.cli --show-graph --thread-id demo
```

选择 `approve` 或 `reject` 审核草稿，输入 `/quit` 退出。CLI 使用配置中的 DeepSeek-V3.2，演示中使用非思考模式。草稿调用使用流式传输，完整内容经校验后才提交审核。可以依次尝试以下四类问题。

| 场景 | 问题 |
|---|---|
| 手册 | What combination of noise, temperature and vibration indicates bearing degradation? Search the simulated manual. |
| 工况 | What are P-102's current simulated temperature, vibration and differential pressure? |
| 维修历史 | What maintenance was performed on the same pump? |
| 综合排查 | Investigate the increased vibration of P-102 using its current status, maintenance history and relevant manual evidence. |

`--show-graph` 从已编译的工作流打印 Mermaid。核心节点和连线如下。

```mermaid
flowchart TD
    START --> begin_turn --> agent
    agent -. 结构化工具调用且预算充足 .-> tools
    tools --> collect_evidence --> agent
    agent -. 收集完成或停止收集 .-> draft_assessment
    agent -. 鉴权失败 .-> END
    draft_assessment -. 有效草稿或证据汇总 .-> human_review
    draft_assessment -. 无可审核结果 .-> END
    human_review --> END
```

| 概念 | 本项目中的含义 |
|---|---|
| State | `MessagesState` 保存消息序列，扩展字段保存当前问题、原始工具结果、检索文档、运行计数、错误、草稿、正式结果与审核状态。 |
| Node | 一个读状态并返回局部更新的步骤。例如 `collect_evidence` 从工具消息提取证据。 |
| Edge | 固定执行顺序。例如工具执行后收集证据，然后回到模型。 |
| Conditional edge | 根据状态选择下一节点。`tools_condition` 检查助手消息是否含真实工具调用，草稿节点根据校验结果决定是否进入审核。 |
| ToolNode | 根据模型生成的调用名和参数执行已绑定的三个工具，生成带调用 ID 的工具消息。 |
| Checkpointing | `InMemorySaver` 按 `thread_id` 保存状态。同一进程和同一图实例中，后续问题可看到最近的用户消息和已批准评估。每轮重新收集证据和计数。不同线程相互隔离，重启会丢失会话和待审草稿。长期记忆需要跨进程的持久化或独立存储，本原型使用线程级内存。 |

有效草稿触发 `interrupt()`，CLI 从检查点显示提案。同一线程用 `Command(resume="approve")` 发布草稿，或用 `Command(resume="reject")` 结束本轮。恢复不会重跑检索。审核结果只影响回答发布，全部数据和设备均为模拟。

工具调用预算为每轮对话 3 轮、累计 6 次，CLI 的图递归上限为 16。模型请求遇到超时、连接失败、限流或选定的暂时性 HTTP 错误时最多再试一次。鉴权与结构校验失败不触发网络重试。校验不合格的评估草稿最多重新生成一次。工具异常转成状态，重排故障沿用检索层的降级行为。日志记录运行 ID、节点、相邻节点事件间耗时和工具状态，省略消息及工具正文。

原始手册内容保存在图状态中。可调用工具的模型只收到手册查询的状态和命中数量，已批准评估也只向它提供设备 ID。正文及此前评估全文传给没有工具绑定的草稿生成器。这使手册正文无法直接影响工具选择。

## 真实执行轨迹

以下摘录来自真实 SiliconFlow 请求。省略了运行 ID 和与本片段无关的字段。非流式验证中，手册题的一次运行完成了审核；综合题的三个工具都成功返回，但草稿请求达到超时上限。

```text
手册题
collect_evidence  tool_rounds=1  tool_calls=1  search_manual=ok
draft_assessment  elapsed_ms=21084.9  review_status=pending
__interrupt__     elapsed_ms=0.7
human_review      elapsed_ms=2.8      review_status=approved

综合题
collect_evidence  tool_rounds=1  tool_calls=1  get_asset_status=ok
collect_evidence  tool_rounds=2  tool_calls=2  get_maintenance_history=ok
collect_evidence  tool_rounds=3  tool_calls=3  search_manual=ok
draft_assessment  elapsed_ms=60578.1  errors=[OpenAITimeoutError]
```

流式草稿验证中，手册题再次完成批准。工况题在使用带单位的证据文本复测后，返回了带引用的 `67.0 °C`，CLI 随后恢复并记录人工拒绝，没有发布评估。

```text
工况题
collect_evidence  tool_rounds=1  tool_calls=1  get_asset_status=ok
draft_assessment  elapsed_ms=19029.6  review_status=pending
__interrupt__     elapsed_ms=0.2
human_review      elapsed_ms=2.9      review_status=rejected
```

维修历史题实际执行了 `get_maintenance_history`，返回 `ok`。最新实时复测中，综合题也完成了三个工具调用，维修历史题和综合题的草稿均未通过本地评估校验，图直接结束。这两类题的实时端到端交付还未验证通过。离线集成测试覆盖同线程追问、线程隔离、多工具与多轮执行、审批恢复、工具异常和预算耗尽。

参考 [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) 和 [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)。
