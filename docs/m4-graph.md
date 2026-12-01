# M4 · LangGraph 工作流、人工审批、断点续跑与流式讲解

> M3 的 Agent 是"一次性"的：进程重启就忘、危险动作直接执行、没有进度反馈。
> M4 把它变成**可控工作流**：图决定流程、状态落库、危险动作暂停等审批、回答逐字流式返回。

---

## 1. 现在能做什么

```bash
make chat-graph                                        # 交互式（遇到建工单会暂停等审批）
uv run python -m app.scripts.graph_chat "充电宝保修多久？" --json
uv run python -m app.scripts.graph_chat "订单 C789 已签收，音箱有划痕，帮我建工单" --json
uv run python -m app.scripts.graph_chat --approve --thread <thread_id>
uv run python -m app.scripts.graph_chat --reject  --thread <thread_id>
```

API（`make api` 后 http://127.0.0.1:8000/docs）：

| 端点 | 作用 |
|---|---|
| `POST /v1/chat` | 一轮对话；可能返回 `status=interrupted`（等审批） |
| `POST /v1/chat/stream` | SSE 流式：`node` 进度 + `token` 逐字 + `done/interrupted` |
| `POST /v1/approvals/{thread_id}` | 审批：`{"decision":"approve"}` / `{"decision":"reject"}` |
| `GET /v1/threads/{thread_id}` | 查看会话状态（验证持久化最直接的接口） |
| `GET /v1/tickets` | 查看模拟后台里的工单（验证审批副作用） |

**实测证据**（真实运行结果）：

```
知识问答：
  steps: route:knowledge → retrieve:5 → grade:relevant → context:injected → verify:ok
  citation_ok: true

建工单：
  第一次 /v1/chat → status=interrupted
    pending: create_ticket(order_id=C789, issue=..., allowed=[approve, edit, reject, respond])
    /v1/threads → interrupted=true, next=["agent"]，且 /v1/tickets 为空（审批前无副作用）
  新进程执行 /v1/approvals → status=completed，工单 T-20261201-001 出现

SSE：
  token 事件 139 个（逐字），node 事件 6 个（进度），最后 done 带完整答案
```

---

## 2. 为什么 M4 要引入 LangGraph

M3 的 agent 循环是"模型决定下一步"，灵活但不可预测：
同一句话可能今天查库、明天不查；检索质量差也会硬答；无法评估、无法复用。

M4 把流程拆成图：

```
        ┌────────────(knowledge / action)─────────────┐
        │                                             ▼
START → route ──(order / chat)──────────┐        retrieve → grade
        │                               │            │        │
        │                               │   (relevant)│        │(首次不相关)
        │                               │            ▼        ▼
        │                               │     inject_context  rewrite
        │                               │            │        │(回到 retrieve)
        └───────────────────────────────┴────────────┴────────┘
                                                     ▼
                                                  agent → verify → END
                                                    │
                                          (create_ticket 调用)
                                                    ▼
                                            ⏸ interrupt 等审批
```

两种 RAG 模式对比：

| | agentic RAG（M3） | controlled RAG（M4） |
|---|---|---|
| 谁决定检索 | 模型（工具调用） | 图（route/grade 节点） |
| 可预测性 | 低 | 高 |
| 灵活性 | 高 | 中（可加节点扩展） |
| 可评估性 | 难（路径不固定） | 易（路径可枚举） |

**生产里最常见的组合**就是本工程这样：图控制主流程（检索/评分/校验/审批），
agent 负责局部工具编排（查订单/建工单）。

---

## 3. 状态设计：图里的"共享内存"

`app/graph/state.py`：

```python
class ChatState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]  # 追加 + 按 id 去重
    route: str
    search_query: str
    retrieved: list[dict]
    grade_ok: bool
    attempts: int
    steps: Annotated[list[str], operator.add]              # 追加
    citation_ok: bool | None
```

四个要点：

1. **reducer 决定合并方式**：`add_messages` / `operator.add` 是追加；
   没有 reducer 的字段是"覆盖"。消息列表必须用 `add_messages`，否则并发分支会互相覆盖。
2. **状态要小**：checkpoint 会把状态序列化进 Postgres，塞整个 `Document` 会越来越慢。
   所以 `retrieved` 只存 `text/source/page/chunk_index/score` 这些必要字段。
3. **能自解释**：`route / grade_ok / attempts / citation_ok`，看字段名就知道流程状态。
4. **待审批动作不进状态**：它挂在图的 checkpoint 上（interrupt 机制），由 LangGraph 管理。

---

## 4. 条件边与"改写重查"循环

`build.py` 里两个条件边：

```python
def after_route(state):   # 需要检索吗？
    return "retrieve" if state["route"] in RETRIEVAL_ROUTES else "agent"

def after_grade(state):   # 资料够用吗？
    if state["grade_ok"]:            return "inject_context"
    if state["attempts"] < 1:        return "rewrite"      # 只改写一次
    return "inject_context"                                # 认了，带着不完美资料回答
```

**为什么最多改写一次？** 这是成本与质量的取舍：
- 无限改写可能陷入"改写→不相关→改写"的循环（每次都要 LLM + 检索）；
- 实测第二次检索通常已经能显著改善；再差说明知识库确实没有这条信息，
  应该让模型如实拒答而不是继续烧钱。

**这是"把循环边界写进图"的价值**：不是靠 agent 自觉，而是流程本身有上限。

---

## 5. Checkpointer：断点续跑的本质

LangGraph 每执行完一个**超步**就把完整状态快照写进数据库，按 `thread_id` 分组。
所以"记忆"不再靠拼接 message 列表，而是"从数据库读回整个图的状态"。

`app/graph/checkpoint.py`：

```python
saver = PostgresSaver.from_conn_string(dsn)   # 连接上下文管理器
saver.setup()                                  # 自动建 checkpoints 系列表
graph = build_graph(checkpointer=saver)
graph.invoke(input, {"configurable": {"thread_id": "..."}})
```

`setup()` 自动建的几类表：
- `checkpoints`：每个超步的状态快照；
- `checkpoint_writes`：节点写入；
- `checkpoint_blobs`：大字段（消息等）。

**实测**：在 CLI 里把对话跑到 interrupt → 杀掉进程 → 换一个新进程执行
`graph_chat --approve --thread demo-approval2`，审批成功、对话继续。
这就是"断点续跑"最直接的验证。

生产注意：
- 状态里可能有敏感对话 → 要考虑加密、保留期、清理策略；
- 表会持续增长 → 需要定期归档（LangGraph 有 TTL/清理配置）；
- `thread_id` 要不可猜（本工程用 `thread-<uuid>`）。

---

## 6. HITL：人工审批怎么实现

### 机制

`create_agent(..., middleware=[HumanInTheLoopMiddleware(interrupt_on={"create_ticket": True})])`

模型发起 `create_ticket` 调用时，中间件不执行工具，而是 `interrupt()`：
图暂停，`invoke` 返回 `__interrupt__`，里面有：

```python
{"action_requests": [{"name": "create_ticket", "args": {...}, "description": "..."}],
 "review_configs": [{"action_name": "create_ticket",
                     "allowed_decisions": ["approve", "edit", "reject", "respond"]}]}
```

审批后恢复：

```python
graph.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
# 或
graph.invoke(Command(resume={"decisions": [{"type": "reject", "message": "用户取消"}]}), config)
```

### 设计要点

1. **审批点在"副作用"上**：`get_order_status`（只读）直接执行；
   `create_ticket`（写）必须审批。判断标准不是"危险不危险"，而是"能不能撤销"。
2. **审批前绝不产生副作用**：实测 approve 前 `/v1/tickets` 为空；
   reject 后依然为空。这是 HITL 的验收标准。
3. **interrupt 会穿透子图**：agent 是父图里的子图，interrupt 从子图冒泡到父图，
   父图用同一个 checkpointer 就能续跑（本工程已验证）。
4. **决策类型可扩展**：`approve / edit / reject / respond`。
   本工程 API 只暴露 approve/reject；`edit`（审批时改参数）是很好的下一步扩展。

---

## 7. 流式：为什么这么难，怎么解决的

### 三个坑（都是实测踩到的）

**坑 1：父图的 `stream_mode="messages"` 拿不到子图 token。**
agent 作为子图运行时，父图的消息流不会把子图内部的 token 冒泡出来——
实测每个节点只产出 1 个 message 事件（整段），而 agent 单独流式时有 99 个 token。

**坑 2：`astream_events` 可以穿透子图，但需要异步执行。**
`graph.astream_events(..., version="v2")` 实测能拿到 155 个 `on_chat_model_stream` 事件，
但异步 API 要求 `AsyncPostgresSaver`；用同步 saver 会报 `NotImplementedError`。

**坑 3：不能把所有消息都当 token 推给前端。**
上下文注入的 `SystemMessage`、路由/评分的结构化输出也会产生事件，
必须先过滤：只转发 `agent` 节点里 `model` 产生的 `on_chat_model_stream`。

### 最终实现

- `app/graph/service.py::astream()`：用 `astream_events` 跟踪"当前父节点"，
  只在 `current_parent == "agent"` 时把 `on_chat_model_stream` 的 text 转成 token 事件；
- 节点进度事件只取父图的 7 个业务节点（route/retrieve/grade/rewrite/inject_context/agent/verify）；
- `POST /v1/chat/stream` 是 `async def` + `AsyncIterator`，返回 SSE。

SSE 格式：

```
event: thread
data: {"thread_id": "..."}

event: node
data: {"node": "route"}

event: token
data: {"text": "**开", "node": "agent"}

event: done
data: {"answer": "...", "steps": [...], "citation_ok": true}
```

---

## 8. 踩坑记录

| 现象 | 原因 | 处理 |
|---|---|---|
| `/v1/chat` 500：`'Settings' object has no attribute 'invoke'` | `ChatService(get_settings())` 把 Settings 当 graph 位置参数传了 | 改为 `ChatService()`；补回归测试断言返回类型 |
| SSE 只收到 1 个 token 事件（整段回答） | 父图 messages 模式不透传子图 token | 改 `astream_events` + AsyncPostgresSaver |
| `NotImplementedError: aget_tuple` | 异步 API 配了同步 PostgresSaver | 增加 `AsyncPostgresSaver`，sync/async 各一套图、共享同一套表 |
| SSE 把检索资料当 token 推给前端 | 未过滤消息来源（SystemMessage/中间节点） | 只转发 `current_parent == agent` 的模型流 |
| 审批前工单就创建了 | HITL 没生效（middleware 顺序/配置错） | 实测验证：approve 前 tickets 为空；middleware 放在最前 |
| 模型坚持给"在途订单"建换货工单 | 用户说"收到有划痕"，但物流显示未签收 | 这是**正确行为**：模型先追问、避免关联错误订单。prompt 里要求"包含已核实事实"起效了 |
| 新进程审批后查不到工单 | 业务后台是内存 mock，跨进程不共享 | 真实系统应落库；本工程工单仅进程内可见（M6 可换真实存储） |

---

## 9. 自测题

<details>
<summary>Q1：LangGraph 的 state reducer 是干什么的？不用会怎样？</summary>

reducer 决定"节点返回的增量如何合并进全局状态"。`add_messages` 会追加消息并按 id 去重，
`operator.add` 会拼接列表。没有 reducer 的字段是**覆盖**语义——
多个节点/分支同时写同一字段时会互相覆盖丢数据（比如消息列表直接赋值会丢历史）。
</details>

<details>
<summary>Q2：checkpoint 到底存了什么？为什么"重启还能续"？</summary>

每个超步结束后，LangGraph 把**整个图状态**（messages、route、retrieved、steps…）
序列化写入 `checkpoints` 表，并记录"下一步该执行哪些节点"。
恢复时按 `thread_id` 读回状态，从记录的下一步继续执行。
所以能续跑的前提是：状态字段都可序列化 + 用同一个 thread_id + 同一个 checkpointer 库。
</details>

<details>
<summary>Q3：interrupt 和普通异常有什么区别？为什么不能用 return 代替？</summary>

普通异常会让执行失败退出；`interrupt()` 是**暂停**：状态和"执行位置"都被 checkpoint 保存，
恢复时从暂停点继续，且可以携带用户决策（approve/edit/reject）。
用 return 做不到"恢复执行"——你必须自己把流程拆成两段、自己保存中间状态，
本质上就是在手写一个更差的 checkpointer。
</details>

<details>
<summary>Q4：为什么 HITL 要放在工具层（middleware），而不是在 agent 外面判断？</summary>

因为决定"要不要调用工具"的是模型。放在工具层（middleware）可以：
① 精确知道"哪个工具、什么参数"；② 不执行就暂停，模型和用户都能看到完整请求；
③ 恢复后工具照常执行，模型继续流程，不需要把流程拆成两段。
在 agent 外面判断只能看到"模型说了什么"，看不到它打算调什么工具。
</details>

<details>
<summary>Q5：controlled RAG 和 agentic RAG 各自的失败模式是什么？</summary>

controlled：路由/评分节点判断错 → 该检索时不检索、或错误改写；
流程固定 → 复杂问题可能不够灵活。
agentic：模型选择不稳定 → 同一问题行为不一致；难以评估、可能反复调用工具；
但面对开放式任务更灵活。
本工程的取舍：主流程用 controlled（可评估、可预测），工具编排交给 agent（灵活）。
</details>

<details>
<summary>Q6：为什么 SSE 要用异步 + astream_events，而不是同步 stream？</summary>

因为 agent 是子图：父图 `stream_mode="messages"` 只拿到子图聚合后的一条消息（实测），
而 `astream_events` 是事件流、能穿透子图拿到 `on_chat_model_stream`。
`astream_events` 属于异步 API，必须配 `AsyncPostgresSaver`；
同步 checkpointer 的异步方法会直接 `NotImplementedError`。
</details>

<details>
<summary>Q7：如果审批时要"改参数再执行"（edit），需要改哪里？</summary>

① API schema 增加 `decisions: [{"type":"edit","args":{...}}]`；
② 审批服务把 args 原样传给 `Command(resume=...)`（middleware 已支持 edit）；
③ 前端展示参数可编辑表单；
④ 测试：断言 edit 后工具实际收到新参数、副作用按新参数发生。
注意 edit 的 args 仍需通过工具的 Pydantic schema 校验（middleware 会校验）。
</details>

<details>
<summary>Q8：这个图如果要接"多租户 + 权限"，你会改哪里？</summary>

① `thread_id` 与 tenant/user 绑定（不能只靠前端传，要鉴权上下文）；
② checkpointer 按租户隔离（不同库/schema）或加密字段；
③ 工具层从鉴权上下文取 user_id，而不是让模型传；
④ `get_order` 必须校验 order 属于当前用户（现在是模拟数据，没有这层）；
⑤ 审计：每次 approve/reject 记操作人。这些都属于 M6 的安全加固范围。
</details>

---

## 10. 下一阶段 M5 预告

现在对话能续、能审批、能流式，但**记忆还是"最近 24 条消息"**：
聊久了会触发摘要（middleware 已埋好），但"用户偏好/关键事实"没有专门存储。

M5 要做：

- 短期记忆策略：摘要触发阈值、保留最近 N 条、摘要质量评估；
- 长期记忆：LangGraph `Store` 按 user_id 存偏好/事实，跨会话生效；
- 记忆的写入时机（显式"记住" vs 隐式抽取）、污染与纠错；
- 在评估集里加"记忆类"用例，量化"记得住"对体验的影响。
