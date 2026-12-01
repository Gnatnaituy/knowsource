# M3 · Function Calling 与 Agent 讲解

> M2 之前，助手只会"回答问题"；M3 让它开始"办事"：查订单、查物流、建工单。
> 这一阶段的核心不是"让模型多调几个工具"，而是 **让工具调用可预测、可测试、可止损**。

---

## 1. 现在能做什么

```bash
make chat                                   # 交互式多轮
uv run python -m app.scripts.chat "订单 A123 到哪了？"
uv run python -m app.scripts.chat "充电宝保修多久？"
uv run python -m app.scripts.chat "订单 A123 收到有划痕，帮我建工单换货" --json
```

实测（DeepSeek）：

| 输入 | Agent 行为 | 结果 |
|---|---|---|
| "订单 A123 到哪了？" | 调 `get_order_status` | 回答含状态/运单号/预计送达，全部来自工具 |
| "充电宝保修多久？" | 调 `search_knowledge_base` | 答案带 `[1][2]` 引用，来自 PDF 第 3 页 |
| "音箱有划痕，帮我建工单" | 依次调 `get_order_status` → `search_knowledge_base` → `create_ticket` | 工单 `T-20261201-001` 创建成功，问题描述自动带上订单事实 |
| "帮我查一下我的订单" | **不调工具**，反问订单号 | 避免猜测/编造 |
| "公司年会什么时候举办？" | 调检索 → 资料不相关 → 明确拒答 | 不编造 |

最后两行是这个阶段最值得关注的行为：**该停的时候停，该问的时候问。**

---

## 2. Agent 循环到底是什么

```
用户消息
   │
   ▼
┌─> 模型（bind_tools 后，能输出 tool_calls）
│      │
│      ├─ 不调工具 ──> 输出最终回答 ──> 结束
│      │
│      └─ 调工具 ──> 执行工具 ──> ToolMessage 追加到对话 ──┐
│                                                        │
└────────────────────────────────────────────────────────┘
```

就这么多。Agent 和 RAG 的本质区别是：RAG 的流程是**你写死**的（检索→生成），
Agent 的流程是**模型决定**的（要不要查、查几次、查完要不要再查）。

所以 Agent 的可靠性 = 三件事：
1. **工具描述质量**（模型选得对不对、参数填得对不对）；
2. **循环边界**（防止无限调用、控制成本）；
3. **失败处理**（工具报错后模型能不能体面收场）。

---

## 3. 工具设计的四条规则

### 规则 1：名字用"动词 + 名词"

`get_order_status` 比 `order_query` 好，`search_knowledge_base` 比 `kb` 好。
模型靠名字做第一层筛选。

### 规则 2：docstring 要说清"什么时候用 / 什么时候别用"

```python
@tool("search_knowledge_base", args_schema=SearchKnowledgeBaseInput)
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """检索企业知识库（产品手册、售后政策、物流规则、员工制度等）。

    适用于：政策条款、产品参数、保修售后规则、流程说明等"文档里有答案"的问题。
    不适用于：订单状态、物流进度、用户个人数据 —— 那些请用订单相关工具。
    """
```

只写"检索知识库"是不够的：模型不知道边界，就会拿它去查订单号。
**"不适用于…"这句话，比"适用于…"更能提升工具选择准确率。**

### 规则 3：参数用 Pydantic + Field description

```python
class GetOrderStatusInput(BaseModel):
    order_id: str = Field(
        description="订单号，字母+数字，例如 A123、B456。必须是用户明确提供的，不要猜测",
        pattern=r"^[A-Za-z]?\d{3,10}$",
    )
```

- `description` 告诉模型格式和示例；
- `pattern` / `min_length` 在**工具执行前**就把脏参数拦下来（模型会收到校验错误并自我修正）；
- 比在函数体里写 `if not ...: raise` 更早、更一致。

### 规则 4：业务错误返回文本，基础设施错误才抛

```python
try:
    order = business.get_order(order_id)
except OrderNotFound:
    return "未找到订单 A123。可能原因：订单号输错……请让用户核对订单号，不要猜测。"
```

- **业务错误**（订单不存在、状态不允许）→ 返回可读文本，模型能基于它继续对话；
- **基础设施错误**（网络超时、鉴权失败）→ 抛异常，交给 `ToolRetryMiddleware` 重试。

如果订单不存在也 `raise`，整个 agent 循环会中断，用户只看到"系统错误"。

---

## 4. middleware：给 Agent 装上刹车和安全带

`create_agent(..., middleware=[...])` 是本阶段最重要的工程手段。
没有 middleware 的 Agent 是一颗"会自己花钱的定时炸弹"。

| middleware | 解决什么 | 本工程配置 |
|---|---|---|
| `PIIMiddleware` | 用户输入里的邮箱/卡号进入模型前脱敏 | email=redact, credit_card=mask |
| `ToolCallLimitMiddleware` | 模型反复调工具时强制止损 | 单轮最多 8 次 |
| `ToolRetryMiddleware` | 工具偶发失败自动重试 | 重试 1 次，仍失败交给模型 |
| `ModelCallLimitMiddleware` | 模型调用次数兜底 | 单轮最多 10 次 |
| `SummarizationMiddleware` | 长对话自动摘要早期内容 | 超过 24 条消息触发（M5 详讲） |

**实测 PII 效果**：输入"我的邮箱是 user@example.com，帮我查订单 A123"，
模型实际收到的消息里邮箱是 `[REDACTED_EMAIL]`——LangSmith trace 里也不会出现明文。

### 为什么不用 `HumanInTheLoopMiddleware`？

因为它是 M4 的主角：`create_ticket` 这类"会改变外部世界"的动作，
应该先弹审批再执行。M3 先把工具跑通，M4 再加这一层。

---

## 5. 怎么离线测试 Agent（不花钱、结果确定）

Agent 循环的测试难点：模型行为不确定。解决办法是**注入脚本化模型**：

```python
model = ScriptedToolCallingModel(responses=[
    AIMessage(content="", tool_calls=[{"name": "get_order_status",
                "args": {"order_id": "A123"}, "id": "call_1", "type": "tool_call"}]),
    AIMessage(content="订单 A123 已发货，运单号 SF1234567890。"),
])
agent = build_agent(settings=offline_settings, model=model, tools=tools)
turn = run_turn(agent, [], user_input="订单 A123 到哪了？")

assert [r.name for r in turn.tool_calls] == ["get_order_status"]
assert "SF1234567890" in turn.tool_calls[0].result
assert "已发货" in turn.answer
```

`tests/fakes.py` 里还提供了 `StubStore`（无数据库的知识库替身）。
这套组合让 8 个 agent 测试 **1.4 秒跑完、零 API 费用**，而且能覆盖：
工具成功、订单不存在、参数校验失败、PII 脱敏、模型先调工具再作答。

> 关键认知：**Agent 的行为 = 模型 + 工具 + 上下文**。
> 把模型替换成脚本，就能确定性地测试"工具层"和"循环逻辑"——
> 这两层恰恰是代码里最需要回归测试的部分。

---

## 6. 踩坑记录

| 现象 | 原因 | 处理 |
|---|---|---|
| 模型该查知识库却直接作答 | 工具描述太笼统，或 system prompt 没强制 | prompt 里写"文档类问题**必须**调用"，工具描述补"不适用于…" |
| 模型把"我的订单"当订单号传 | 参数 schema 没给格式/示例 | `Field(description=..., pattern=...)` + prompt 要求缺信息先追问 |
| 工具抛异常导致整轮失败 | 业务错误也 raise 了 | 业务错误返回文本；只有基础设施错误才抛 |
| Agent 反复调工具停不下来 | 没有调用上限 | `ToolCallLimitMiddleware` |
| 测试调真实模型，又慢又贵又不稳 | 没有替换模型 | `ScriptedToolCallingModel` |
| 工单描述太简略，客服看不懂 | 模型只写"要换货" | prompt 要求"包含用户诉求 + 已核实事实"；实测会自动带上订单号/物流 |
| 知识库里没有答案时模型硬答 | 检索总会返回 top_k，模型可能误用 | 工具返回资料时明确"只能使用这些资料"；实测模型能识别不相关并拒答 |

---

## 7. 自测题

<details>
<summary>Q1：Agent 循环的终止条件有哪些？为什么必须有多个？</summary>

正常终止：模型不再输出 `tool_calls`（给出最终回答）。
异常终止：工具调用次数上限、模型调用次数上限、超时/异常。
必须有多个是因为单一条件会失效：模型可能一直调工具不回答（工具上限），
工具上限触发后可能还有其它路径继续调用模型（模型上限兜底）。
**工程上对"可能不收敛的循环"，永远要有硬上限。**
</details>

<details>
<summary>Q2：为什么业务错误要返回文本而不是抛异常？</summary>

抛异常会打断 agent 循环，模型没有机会向用户解释，用户只看到系统错误。
返回文本（"未找到订单 A123，请核对订单号"）让模型基于这个事实继续对话：
它可以向用户追问、建议联系人工、或者换一种方式帮忙。
判断标准：**这个错误是"用户可以理解并采取行动的信息"，还是"系统本身坏了"。**
</details>

<details>
<summary>Q3：工具描述里为什么要写"什么时候别用"？</summary>

模型选工具的依据主要来自工具描述。只写"能做什么"，模型容易越界使用
（比如拿知识库工具查订单）；写清边界（"不适用于订单/个人数据"）能显著降低误选。
这和写 API 文档给人类看是一个道理：好的文档不只说"能干什么"，也说"不该怎么用"。
</details>

<details>
<summary>Q4：PIIMiddleware 在哪个环节生效？它防的是什么？</summary>

在消息进入模型前（`apply_to_input=True`）对用户输入做检测和替换（redact/mask/block）。
它防的是：敏感信息进入 LLM 供应商、进入 trace 系统、被日志记录。
注意它不是万能的：自定义格式的敏感数据（如内部工号规则）需要自定义 detector；
它也不防模型输出里重新编造敏感信息（那要靠输出审核）。
</details>

<details>
<summary>Q5：为什么测试里要注入 ScriptedToolCallingModel，而不是用真实模型？</summary>

三个原因：① 成本（每次测试都调 API）；② 确定性（模型可能这次调工具、下次不调，
测试会随机失败）；③ 可断言（脚本能精确制造"先调工具再回答""工具报错"等场景）。
真实模型的行为验证放在少量手工/线上验证里，不放进单元测试。
</details>

<details>
<summary>Q6：`get_order_status` 为什么必须传订单号，而不是让工具自己去"查用户最近的订单"？</summary>

① 安全：工具不应该隐式使用"当前用户"上下文（多租户场景容易越权）；
② 可预测：显式参数让调用可审计、可复现；
③ 模型行为：缺参数时要求模型追问，比"猜一个"安全。
真实系统里用户身份应该来自鉴权上下文而不是模型参数——这属于 M6 的安全加固范围。
</details>

<details>
<summary>Q7：如果给 Agent 加第 4 个工具（比如"发短信"），你会先改哪里？</summary>

顺序是：① 先想清楚"什么时候用、什么时候别用"（边界）；② 写 Pydantic schema
（参数格式、校验）；③ 实现工具（错误分层）；④ 加进 system prompt 的路由规则；
⑤ 写离线测试（成功/参数错误/业务错误）；⑥ 如果是危险动作，加 `HumanInTheLoopMiddleware`。
**工具不是"写完函数就完事"，契约（描述+schema）比实现更影响可靠性。**
</details>

<details>
<summary>Q8：Agent 的 trace 和 RAG 的 trace 有什么不同？怎么用它排查问题？</summary>

RAG trace 是固定结构（retrieve → generate）；Agent trace 是**动态树**：
一次 run 里可能有多个 llm、多个 tool 分支，顺序和次数由模型决定。
排查顺序：① 该调工具时调了吗（工具选择）；② 参数对吗（schema）；③ 工具返回什么
（数据质量）；④ 模型基于返回给了什么回答（prompt）。
LangSmith 上可以按 `run_type=tool` 过滤，直接看每个工具调用的输入输出。
</details>

---

## 8. 下一阶段 M4 预告

M3 的 Agent 是"一次性"的：进程重启就忘、危险动作直接执行。
M4 会用 LangGraph 把它变成一个**可控的工作流**：

- 自定义状态图：route → retrieve → agent → verify_citations；
- `PostgresSaver` 持久化：多轮对话可断点续跑、重启不丢；
- `interrupt()` 人工审批：`create_ticket` 前暂停，批准后才执行；
- 流式输出（SSE）：前端能看到逐字回答和"正在查订单…"的过程。

那时 `create_ticket` 会从"直接执行"变成"先暂停等审批"——
这是 Agent 从 demo 走向生产的关键一步。
