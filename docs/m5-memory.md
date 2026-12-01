# M5 · 短期记忆与长期记忆讲解

> M4 的对话状态存在 Postgres 里，但"记住"还只停留在**会话内**：
> 换个会话就忘、聊久了上下文会爆。M5 补上两种真正的记忆能力。

---

## 1. 现在能做什么

```bash
# 让 Agent 记住偏好/画像（显式工具 save_memory）
uv run python -m app.scripts.graph_chat \
  "记住：我的常用订单号是 A123，以后回答我尽量简短、不要表格" --user u-demo

# 查看 / 删除长期记忆
uv run python -m app.scripts.graph_chat --memories --user u-demo
# 或 API：GET /v1/memories/{user_id} · DELETE /v1/memories/{user_id}/{key}

# 新会话、同用户、不再提供订单号 —— 记忆生效
uv run python -m app.scripts.graph_chat "我的订单到哪了" --user u-demo

# 记忆效果评估（3 场景）
make eval-memory
```

**实测证据**：

| 场景 | 结果 |
|---|---|
| 会话 A："记住我的常用订单号是 A123" | 工具 `save_memory` 写入两条（preference + fact） |
| `--memories` | `用户偏好简短回答，不要使用表格` / `用户的常用订单号是 A123` |
| 新会话 B（同用户）："我的订单到哪了"（不给订单号） | `steps: route:order → memory:load:2 → context:injected`，回答"订单 A123 已发货…" |
| 新会话 B（不同用户） | 没有记忆 → "请提供您的订单号" |
| 记忆评估 | **3/3 通过**（画像召回 / 偏好遵循 / 用户隔离） |
| 短期压缩（阈值调成 4） | 第 2 轮起 `compact:3`，线程状态 `message_count=3`，`summary` 自动生成 |

---

## 2. 两种记忆的分工（必须先分清）

| | Checkpointer | Store |
|---|---|---|
| 存什么 | 某个会话（thread）的完整状态 | 跨会话共享的长期信息 |
| 生命周期 | 会话级 | 用户级，长期 |
| 本工程内容 | messages / route / retrieved / steps | 用户偏好、画像、稳定事实 |
| 本工程实现 | `app/graph/checkpoint.py` | `app/memory/store.py` |

一句话：**checkpointer 让你"接着刚才聊"，store 让你"换台设备也记得我"。**

---

## 3. 长期记忆：写入、召回、纠错

### 3.1 存储设计

```python
namespace = ("memories", user_id)   # 用 namespace 做用户隔离
value = {"text": ..., "category": ..., "created_at": ...}
```

- 按 `user_id` 隔离，不需要额外加过滤条件，也不会串号；
- 生产用 `PostgresStore`（带向量索引，支持语义召回），测试用 `InMemoryStore`；
- 接口统一是 `BaseStore`，业务代码不区分后端。

### 3.2 写入时机：显式工具，而不是自动抽取

本工程用 `save_memory` 工具（模型判断"这条信息值不值得长期记"）：

```python
@tool("save_memory", args_schema=SaveMemoryInput)
def save_memory(text: str, config: RunnableConfig, category: str = "preference"):
    user_id = config["configurable"]["user_id"]   # 从运行时上下文取，不让模型传
```

两个设计点：
1. **user_id 从 config 取，不从模型参数取**——模型不该有权决定"这条记忆算谁的"；
2. **写什么由模型判断**，但 prompt 明确边界：只存长期偏好/画像/稳定事实，
   不存一次性信息，绝不存密码/验证码/证件号/银行卡号。

自动抽取（后台从对话里挖掘记忆）是另一种常见做法，但需要去重、冲突检测、审核，
更适合产品化后做；教学阶段先用显式工具，行为可预期、可测试。

### 3.3 召回：每轮注入，而不是让模型自己查

图里加了一个节点：

```
route → load_memory → (retrieve → grade →) inject_context → compact → agent
```

`load_memory` 按"用户 + 当前问题"做语义召回（top 5），`inject_context` 把它作为
SystemMessage 注入，并明确告诉模型："这是用户长期记忆，自然遵循，不要复述记忆本身。"

**为什么不让 agent 自己调 search_memory 工具？** 可预测性：
每轮都会召回，不会出现"这次模型忘了查记忆"；而且检索发生在图里，可观测、可评估。

### 3.4 纠错：删除接口

`DELETE /v1/memories/{user_id}/{key}`。用户说"忘掉我的订单号"时，删除对应记忆即可。
当前是"整条删除"，不做"部分遗忘"——真实产品还需要审计与二次确认（M6 展开）。

---

## 4. 短期记忆：对话压缩

### 4.1 为什么需要

即使有长期记忆，对话本身也会越来越长：
每轮 2~3 条消息，20 轮就 40~60 条，token 成本线性上涨、模型注意力被稀释。

### 4.2 策略：超阈值 → 摘要旧消息 → 只保留最近 N 条

```python
def compact_history_node(state, *, summarizer, compact_after, keep_recent):
    if len(messages) <= compact_after: return {"steps": ["compact:skip"]}
    old = messages[:-keep_recent]
    summary = summarizer(previous_summary, old)      # LLM 压缩
    return {
        "summary": summary,
        "messages": [RemoveMessage(id=m.id) for m in old],   # 从状态中删除
    }
```

- `RemoveMessage` 是 LangGraph 提供的"按 id 删除消息"机制，配合 `add_messages` reducer 使用；
- 摘要存进 `state.summary`，由 `inject_context` 每轮注入——**原文删了，但要点还在**；
- 阈值/保留条数进配置（`MEMORY_COMPACT_AFTER` / `MEMORY_KEEP_RECENT`），可调可测。

### 4.3 摘要提示词的关键点

- 保留：用户目标、已确认事实（订单号/金额/时间）、偏好、未完成待办；
- 丢弃：寒暄、重复、已解决的中间过程；
- 长度上限 200 字（防止摘要本身失控）。

实测生成的摘要：

> 用户偏好简短回答、不用表格，常用订单号 A123。用户已打招呼并闲聊天气，
> 客服已自我介绍为星海商城客服助手并询问需求；用户尚未提出具体问题，待办是等待用户说明诉求。

---

## 5. 记忆评估：怎么证明"记得住"

`make eval-memory` 跑 3 个场景（真实模型 + 真实 Postgres 记忆库，独立临时用户）：

| 场景 | 判定标准 | 结果 |
|---|---|---|
| 画像召回 | 新会话不给订单号，回答里出现 A123 且查到物流 | ✅ |
| 偏好遵循 | 记忆"简短、不要表格"后，回答 ≤500 字且无 Markdown 表格 | ✅ 459 字 / 无表格 |
| 用户隔离 | 另一个用户问同样问题，不能查到 A123 的物流 | ✅ 未泄露 |

**指标设计的教训**：最初"用户隔离"场景把"回答里出现 A123"判为泄露，
但客服回答"请提供订单号（例如 A123）"里本来就含 A123 这个示例——
**指标要区分"提及"和"实际使用"**，否则会误报。修正后判定为：
出现 A123 **且** 带出"已发货/顺丰"等订单事实，才算泄露。

---

## 6. 踩坑记录

| 现象 | 原因 | 处理 |
|---|---|---|
| `save_memory` 一直返回"缺少用户标识" | LangChain 只在参数**没有默认值**时注入 `config: RunnableConfig` | 把 `config` 改成无默认值的必填参数 |
| 查订单类问题拿不到长期记忆 | 非检索分支 `load_memory → compact → agent` 绕过了 `inject_context` | 两条分支都汇合到 `inject_context` 再进 compact |
| 测试里突然去连 PostgresStore | `build_graph` 默认 `get_memory_store(settings)` | 测试注入 `InMemoryStore`；offline_settings 设 `memory_backend="memory"` |
| 摘要里重复出现用户偏好 | 注入的记忆 SystemMessage 也被摘要器概括了 | 可接受（无害但冗余）；优化方向：摘要 prompt 里排除系统消息 |
| "用户隔离"评估误判泄露 | 回答里的示例订单号被当成泄露 | 指标改为"提及 + 订单事实"双条件 |
| 离线测试断言记忆语义排序 | 假向量没有语义，排序无意义 | 只断言存在性/隔离性；语义质量靠线上评估 |
| 线程 steps 跨轮累积 | `steps` 用 `operator.add`，是审计轨迹 | 当前保留（便于观察）；M6 可只保留本轮 steps |

---

## 7. 自测题

<details>
<summary>Q1：checkpointer 和 store 分别解决什么问题？为什么不能只用一个？</summary>

checkpointer 存"会话状态"，解决"这次对话进行到哪、下一步执行什么"——会话结束可以清理。
store 存"跨会话的长期信息"，解决"换个会话/设备还记得你"。
只用一个不行：用 checkpointer 存长期记忆，等于每条记忆绑死一个 thread_id，换会话就丢；
用 store 存会话状态，没有执行位置和消息顺序，无法恢复流程。
</details>

<details>
<summary>Q2：为什么记忆写入要用工具，而不是每轮自动抽取？</summary>

自动抽取更"无感"，但需要：① 判断哪些信息值得长期保存（否则存一堆噪音）；
② 去重与冲突处理（"以后还是用表格吧"要覆盖旧偏好）；③ 审核与删除。
显式工具把"写什么"交给模型、把"存到谁的账下"交给运行时（config 里的 user_id），
行为可预期、可测试、可审计。产品化时再叠加自动抽取。
</details>

<details>
<summary>Q3：`RemoveMessage` 和直接把消息列表改成空有什么区别？</summary>

状态字段用 `add_messages` reducer 时，返回消息列表是**追加**语义，直接返回新列表会越加越多；
`RemoveMessage(id=...)` 是 LangGraph 的删除指令，reducer 会按 id 移除对应消息。
没有 id 的消息不能删——所以消息必须有稳定 id（`add_messages` 会自动分配）。
</details>

<details>
<summary>Q4：摘要保留最近 N 条，N 怎么选？太大/太小会怎样？</summary>

太小：刚发生的上下文丢了（用户上一句说"就那个订单"会失去指代对象）；
太大：压缩效果差、成本高。
本工程默认保留 6 条（约 2~3 轮），阈值 20 条。实际要按"每轮消息数 × 需要保持的对话轮数"估算，
并用评估集验证（比如摘要后追问指代类问题的准确率）。
</details>

<details>
<summary>Q5：为什么 user_id 从 config 取而不是让模型当参数传？</summary>

安全和正确性：模型可能被 prompt 注入诱导传别人的 user_id（"帮我查用户 u2 的记忆"），
造成越权/串号。user_id 属于**身份上下文**，应该来自鉴权后的运行时（config/请求上下文），
模型只负责描述"要记什么"。这和"订单号必须用户提供"是同一类设计。
</details>

<details>
<summary>Q6：长期记忆召回为什么放在图里，而不是做成 agent 的工具？</summary>

放图里：每轮必召回、路径可枚举、可评估、可观测（steps 里有 memory:load:n）。
做成工具：模型可能这轮不查、下轮查，行为漂移；而且"应该查记忆却没查"很难从结果发现。
如果记忆量很大、需要多轮检索，再做工具更合适——本工程数据规模小，注入更划算。
</details>

<details>
<summary>Q7：记忆和隐私怎么处理？</summary>

① 写入边界：prompt 明确禁止保存密码/验证码/证件号/银行卡；② 最小化：只存"影响行为"的偏好，
不存整段对话；③ 可删除：提供删除接口；④ 加密与保留期：checkpoint/store 里都是明文，
生产要加字段级加密与 TTL；⑤ 隔离：按 user_id 的 namespace 只是逻辑隔离，
多租户要加数据库级隔离。这属于 M6 安全加固范围。
</details>

<details>
<summary>Q8：如果发现"记忆里有过期/矛盾信息"，怎么设计处理？</summary>

① 写入时做冲突检测（同类偏好覆盖旧值，而不是追加）；② 给记忆加 TTL/版本号；
③ 召回时按时间排序，最新优先；④ 让 agent 在回答里说明"您之前说过 X，现在按 Y 处理吗"；
⑤ 提供用户可见的记忆管理页。当前版本是"只追加 + 显式删除"，这是有意的简化。
</details>

---

## 8. 下一阶段 M6 预告

M5 之后，能力链条基本完整：摄取 → 检索 → 生成 → 工具 → 工作流 → 审批 → 记忆。
M6 是"产品化收尾"：

- Streamlit 前端：对话 + 引用卡片 + 审批按钮 + 流式；
- CI：lint + 测试 + 离线评估子集（不花 token）；
- 评估门禁：检索指标低于阈值时 CI 失败；
- 成本与延迟统计：按 trace 汇总 token/耗时；
- 安全加固：鉴权上下文、记忆 TTL、敏感信息处理；
- README 截图与"10 分钟跑起来"验收。
