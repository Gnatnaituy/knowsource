# ROADMAP · 知源 · KnowSource

> 这份文档是**整个学习工程的设计图**。先通读一遍再写代码，比边写边猜有效得多。
> 每个里程碑都有"验收标准"——达不到就不进入下一阶段，避免"跑起来了但没学到"。

---

## 1. 要做一个什么东西

**一句话**：一个企业内部助手，既能**基于私有文档回答并给出引用**，又能**调用业务系统执行动作**，
危险动作**停下来等人工审批**，全程可观测、可评测。

### 用户故事（最终形态）

| # | 场景 | 涉及能力 |
|---|---|---|
| 1 | 员工问"我们退款政策是几天？" → 基于内部制度文档回答，附文档名+页码 | RAG、引用 |
| 2 | 员工问"上个月的退货率是多少？" → 调工具查业务库 | Function Calling |
| 3 | 员工说"帮我给订单 A123 开一个退款工单" → Agent 调工具，**弹审批**，批准后执行 | Agent、HITL |
| 4 | 对话超过 20 轮 → 自动摘要早期内容，保留关键事实 | 短期记忆 |
| 5 | 用户说"以后回答简短点" → 记入长期偏好，下次生效 | 长期记忆 |
| 6 | 运营想看"昨天回答质量如何/哪类问题答错了" → LangSmith 上按项目筛选 trace | 可观测 |

### 为什么这个项目适合学习

它不是"文档问答 demo"，也不是"agent 玩具"，而是把两条主线放进同一个产品：

```
RAG（知识从哪来）  ×  Agent（动作怎么做）  ×  工程（怎么可靠、可观测、可评估）
```

缺任何一条，都会变成"能演示但落不了地"的项目。

---

## 2. 架构

```mermaid
flowchart LR
    subgraph OFF["离线：摄取管线"]
        D1[PDF / Word / Markdown / 网页]
        D2[loader 解析 + 元数据]
        D3[splitter 分块<br/>固定 / 语义 / 父子]
        D4[Qwen embedding]
        D5[(Postgres + pgvector<br/>chunks + 向量 + 元数据)]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph ON["在线：问答与执行"]
        U[用户] --> API[FastAPI<br/>/query /chat/stream]
        API --> G[LangGraph 状态机]
        G --> RW[query 改写]
        RW --> HS[混合检索<br/>向量 + BM25 → RRF]
        HS --> RR[Qwen rerank]
        RR --> GEN[生成 + 引用校验]
        GEN --> API
        G -.工具调用.-> T1[search_knowledge_base]
        G -.工具调用.-> T2[get_order_status]
        G -.工具调用.-> T3[create_ticket]
        T3 --> HITL{interrupt<br/>人工审批}
        HITL -->|批准| T3
        HITL -->|拒绝| GEN
    end

    D5 --> HS
    G -.trace.-> LS[(LangSmith)]
    M[记忆] -.短期摘要.-> G
    M -.长期偏好.-> G
```

### 分层约定（M0 就已经定好）

```
api/           HTTP 协议层：只做参数校验、状态码、响应组装
graph/         LangGraph 编排层：状态、节点、条件边、中断恢复
agent/         工具与 Agent 层：工具定义、schema、错误处理
rag/           检索层：解析、分块、存储、召回、重排
llm.py embeddings.py rerank.py   模型接入层：所有 provider 差异收敛在这里
config.py errors.py              基础设施：配置、异常
observability.py tracers.py      可观测：LangSmith + 本地 trace
```

**依赖方向只能自上而下**。`rag/` 不允许 import `api/`，`agent/` 不允许直接读环境变量。
这条约束会在 M2 重构时救你一命。

---

## 3. 技术选型与理由

| 选择 | 版本 | 为什么 | 放弃的方案 |
|---|---|---|---|
| LangChain | 1.5.x | 组件生态全；1.x 的 `create_agent` 已是标准抽象 | 手写 HTTP 调用（学不到检索/工具抽象） |
| LangGraph | 1.2.x | 有状态流程、checkpointer、interrupt 是真实 Agent 的刚需 | 纯 `create_agent`（审批/断点续跑做不了） |
| LangSmith | 0.16.x | 零侵入 trace + 数据集评测，学习闭环最短 | 纯自建（先学会再自建） |
| DeepSeek | `deepseek-chat` | 便宜、中文强、OpenAI 兼容 | GPT-4o（成本高）/ 本地模型（效果不稳） |
| Qwen embedding | `text-embedding-v4` 1024 维 | 中文语义检索效果好；与 rerank 同一个 Key | OpenAI embedding（国内不便） |
| Qwen rerank | `gte-rerank-v2` | cross-encoder 精度显著高于纯向量 | 不重排（RAG 质量差一档） |
| Postgres + pgvector | pg17 / 0.8 | 一个数据库同时存业务数据和向量，可 SQL 调试 | Chroma（玩具感）/ ES（太重） |
| FastAPI | 0.165 | SSE 流式、类型校验、自动文档 | Flask（无异步） |

版本固定策略：`pyproject.toml` 用宽松上限（`<2`），`uv.lock` 锁精确版本。
两者都要提交——前者表达兼容意图，后者保证可复现。

---

## 4. 里程碑

每个阶段：**目标 → 你会亲手实现的 → 涉及知识点 → 验收标准**。
标 ⏱ 的是业余时间的粗略估计。

### M0 工程骨架 ⏱ 0.5 天 ✅ 已完成

- **目标**：环境、配置、模型接入、LangSmith、健康检查全部就位，能证明"我的机器能跑"。
- **产出**：`config/errors/bootstrap/observability/llm/embeddings/rerank/health/api/main/tracers/smoke` + 测试 + Docker。
- **知识点**：配置分层、`SecretStr`、provider 抽象、LangSmith 零侵入接入、callback 机制、FastAPI 健康检查语义。
- **验收**：`make smoke` 全绿；`/health/ready` 返回 200 且能看到 pgvector 版本；`pytest` 全过；LangSmith 网页能看到 trace。
- **讲解**：[docs/m0-bootstrap.md](m0-bootstrap.md)

### M1 文档摄取与最小可用 RAG ⏱ 1~2 天 ✅ 已完成

- **目标**：扔进一个 PDF/Markdown，能问出答案并带引用。
- **实现**：
  - `rag/loader.py`：PDF（pypdf）、Markdown、纯文本；抽出 `source / page / title / hash` 元数据；
  - `rag/splitter.py`：先做固定窗口 + overlap（M2 再对比语义/父子块）；
  - `rag/store.py`：`langchain-postgres` 的 PGVector 封装：建表、写入、删除、按元数据过滤；
  - `rag/pipeline.py`：`ingest()` 与 `answer()`；
  - `scripts/ingest.py`、`scripts/ask.py`。
- **知识点**：文档解析的脏活、chunk_size/overlap 的取舍、embedding 批处理、向量表结构、相似度检索、引用拼装。
- **验收**：`make ingest` 后 `make ask "退款几天到账"` 返回带引用的答案；`make db-psql` 能看到 15 个块；LangSmith 里能看到 `ChatDeepSeek` 的 trace。均已实测通过 👍

### M2 RAG 调优与评估 ⏱ 2~3 天 ✅ 已完成

- **目标**：从"能答"到"答得准"，并且**用数据证明**变好了。
- **实现**：
  - 混合检索：向量 + BM25（Python `rank_bm25`，中文用 jieba 分词）→ RRF 融合；
  - rerank 接入（`app/rerank.py` 已就绪），top_k 可配置；
  - ~~query 改写~~：**推迟到 M4**——单轮场景没有指代，改写没有收益；多轮里才有价值，
    这是"用数据决定要不要做"的例子，不是漏做；
  - 建 50 题评估集 `data/eval/qa.jsonl`（问题 / 标准答案 / 出处）；
  - `scripts/eval.py`：本地指标对比 + 一键推送 LangSmith 实验（缓存预测，不重复花 token）。
- **知识点**：chunking 策略对比、混合检索为什么有效、RRF、cross-encoder 的价值、RAG 评估指标（召回率 / 上下文精度 / 忠实度）、实验设计（一次只改一个变量）。
- **验收**：LangSmith 上有 3 组实验（纯向量 / +BM25 / +rerank），指标表格写进 [docs/m2-tuning.md](m2-tuning.md)，能说出"哪一档提升来自哪个改动"。✅ 已完成

### M3 工具化与 Agent ⏱ 2 天 ✅ 已完成

- **目标**：助手能"办事"，而不只是"说话"。
- **实现**：
  - `agent/tools.py`：`search_knowledge_base`（封装 M1/M2 检索）、`get_order_status`、`create_ticket`；
  - 工具体验细节：Pydantic schema + `Field(description=...)`（模型靠这个选工具）、参数校验失败自动回传、超时与重试、并行调用；
  - `agent/assistant.py`：`create_agent(model, tools, system_prompt)` + middleware（摘要压缩、PII 脱敏）；
  - `scripts/chat.py`：多轮 CLI。
- **知识点**：function calling 的完整生命周期、tool 描述怎么写才被正确选中、结构化输出、agent 循环的终止条件、middleware 解决什么横切问题。
- **验收**：问"订单 A123 到哪了"会自动调 `get_order_status`；问"退款政策"会调检索；缺订单号时会追问；LangSmith 里能看到 `tool` run。✅ 实测通过，见 [docs/m3-agent.md](m3-agent.md)

### M4 LangGraph 工作流与人工审批 ⏱ 2~3 天 ✅ 已完成

- **目标**：把"能跑"变成"可控"：可暂停、可恢复、可审批、可流式。
- **实现**：
  - `graph/state.py`：`MessagesState` + 自定义字段（retrieved_docs / citations / pending_action）；
  - `graph/build.py`：`route → retrieve → grade → agent → verify_citations → END`，条件边处理"检索不相关→重写再查"；
  - Checkpointer：`PostgresSaver`，同一 `thread_id` 多轮持久化，可断点续跑；
  - `interrupt()`：`create_ticket` 前暂停，`Command(resume=...)` 批准/拒绝；
  - 流式：`astream_events` / `stream_mode="messages"` → SSE 接口；
  - `POST /v1/chat`、`POST /v1/chat/stream`、`POST /v1/approvals/{thread_id}`。
- **知识点**：状态机思维、reducer（`add_messages`）、条件边 vs 子图、checkpoint 的粒度、interrupt/resume 语义、流式三种模式的差别。
- **验收**：多轮对话中断进程重启后能接着聊；审批接口能暂停并恢复；SSE 能看到逐 token 输出；LangSmith 里 graph 的每个节点是独立 run。
  ✅ 已实测：跨进程审批续跑、approve 前无副作用、SSE 139 个 token 事件，见 [docs/m4-graph.md](m4-graph.md)

### M5 记忆与多轮 ⏱ 1~2 天 ✅ 已完成

- **目标**：有"记性"，但不爆上下文。
- **实现**：短期记忆（超长对话摘要 middleware + 保留最近 N 轮）、长期记忆（LangGraph `Store` 存用户偏好/事实，按 user_id 隔离）、记忆的写入时机（显式 vs 隐式抽取）。
- **知识点**：上下文窗口管理、摘要触发的 token 阈值、长期记忆的读写设计、记忆污染与纠错。
- **验收**：聊 30 轮后早期信息仍可用；换个会话仍记得用户偏好；`make db-psql` 能看到 store 表。
  ✅ 已实测：新会话仅凭"记住的订单号"查到物流；压缩后 message_count 稳定、摘要自动生成；
  记忆评估 3/3 通过。见 [docs/m5-memory.md](m5-memory.md)

### M6 前端、评估门禁与收官 ⏱ 2~3 天 ✅ 已完成

- **目标**：像一个真产品；并且能证明"改坏了自己知道"。
- **实现**：
  - Streamlit 前端（对话 + 引用卡片 + 审批按钮 + 流式）；
  - CI：lint + test + 离线评估子集（不花 token）；
  - 评估门禁：M2 的评估集接入 CI（阈值不达标则失败）；
  - 成本与延迟统计：按 trace 汇总 token / 耗时，输出日报；
  - `docker compose up` 一键起全栈；README 补截图。
- **知识点**：评估驱动开发（eval-driven development）、LLM 应用的成本结构、限流与降级、发布流程。
- **验收**：新人 clone 后照着 README 能 10 分钟跑起来；CI 绿；能展示一份"本周质量/成本"报告。
  ✅ 已完成：Streamlit 前端、`/v1/metrics` 运行指标、CI（ruff + 91 个离线测试 + 46 题检索门禁）、
  轻量鉴权、`make ui/admin/api/ci` 均已落地。两处与计划的差异：README 暂无截图；"一键全栈"
  实际是 `make api` + `make ui` 两条命令（compose 只负责数据库）。详见
  [docs/m6-product.md](m6-product.md)

### M6.5 后台管理台（可选扩展）✅ 已完成

- **目标**：把运营视角补齐——不进 psql 也能管理知识库、记忆、工单、指标和门禁。
- **实现**：`frontend/admin_app.py`（`make admin`，端口 8502）+ 管理 API（知识库列表/删除/摄取、
  记忆、工单状态、`/v1/metrics`、离线门禁触发）；HTTP 封装复用 `frontend_client.py`，前端只负责展示。
- **知识点**：管理面的最小暴露与鉴权、列表/删除/摄取的幂等性、把运维手工操作产品化。
- **验收**：`make admin` 能看到知识库列表并删除/重新摄取；记忆、工单、指标、门禁各页可读。
  ✅ 已实测：管理 API 与前端均有离线测试覆盖（`tests/test_admin.py`、`tests/test_product.py`）。

---

## 5. 知识点覆盖矩阵

| 知识点 | 出现阶段 | 深度 | 具体落点 |
|---|---|---|---|
| RAG 解析与分块 | M1/M2 | ★★★★★ | 4 种分块策略对比、父子块 |
| 向量检索 | M1 | ★★★★ | pgvector、相似度、元数据过滤 |
| 混合检索 / RRF | M2 | ★★★★ | BM25 + 向量融合 |
| 重排序 | M2 | ★★★★ | gte-rerank-v2、top_k 取舍 |
| 引用与忠实度 | M1/M4 | ★★★★ | 引用校验节点、评估指标 |
| RAG 评估 | M2/M6 | ★★★★★ | 数据集、evaluator、实验对比 |
| LangChain 组件 | M1/M3 | ★★★★ | loader/splitter/retriever/tool/LCEL |
| Function calling | M3 | ★★★★ | schema、并行、错误回传、强制工具选择 |
| Agent 循环 | M3 | ★★★★ | create_agent、middleware、终止条件 |
| LangGraph | M4 | ★★★★★ | 状态、条件边、checkpoint、interrupt、流式 |
| 多轮与记忆 | M5 | ★★★★ | 摘要、长期 Store |
| LangSmith | M0→M6 | ★★★★ | trace、dataset、experiment、监控 |
| 工程化 | 全程 | ★★★★ | 分层、配置、测试、Docker、CI、健康检查 |
| 安全与可控 | M3/M4 | ★★★★ | 审批、PII、只读工具、注入防护 |

---

## 6. 评估策略（M2 起建立，M6 进门禁）

三层评估，由便宜到贵：

1. **检索层**（不需要 LLM，快）：`recall@k`、`MRR`、`命中率`。
2. **生成层**（LLM-as-judge）：
   - 忠实度：答案是否只依据检索到的内容（防幻觉）；
   - 相关性：是否回答了问题；
   - 引用正确率：引用的文档是否真的支持该结论。
3. **端到端**（人工 + 标注队列）：抽样 20 条人工打分，沉淀成新数据集。

LangSmith 里的组织方式：
- Dataset：`kb-eval-50`（问题 + 标准答案 + 关键出处）
- Experiment：每次改检索/提示词跑一次，命名带日期和变更点
- Evaluator：自定义 Python 函数（结构化打分 > 0-10 口语评分）

**关键纪律**：一次实验只改一个变量，否则指标涨了也不知道为什么。

---

## 7. 目录结构（最终形态）

```
knowsource/
├── docker-compose.yml
├── infra/init.sql
├── docs/            # ROADMAP + 每阶段讲解 + 评估报告
├── data/
│   ├── raw/         # 你自己要摄取的文档
│   ├── eval/        # 评估集（M2）
│   └── fixtures/    # 样例知识库 / 测试 fixture
├── src/app/
│   ├── config.py errors.py bootstrap.py
│   ├── observability.py tracers.py
│   ├── llm.py embeddings.py rerank.py health.py
│   ├── api/routes.py
│   ├── rag/         # loader splitter store retriever pipeline prompts
│   ├── agent/       # tools assistant middleware
│   ├── graph/       # state build nodes
│   └── scripts/     # smoke ingest ask eval chat
├── frontend/        # Streamlit（M6）
└── tests/
```

---

## 8. 风险与取舍（提前想清楚，省得中途翻车）

| 风险 | 应对 |
|---|---|
| 范围膨胀（想做的太多） | 严格按里程碑验收；M6 之前不做前端美化 |
| 中文 BM25 效果差 | 用 jieba 预分词 + `rank_bm25`；规模大了换 ES/OpenSearch |
| 评测集太小导致自欺 | 50 题起步，覆盖 5 类问题；每类至少 8 题 |
| LLM 成本失控 | trace 里统计 token；评估用便宜模型；开发期多用 fake |
| LangSmith 免费额度 5k traces/月 | 开发期 `LANGSMITH_TRACING=false`，只在验证时打开；用 sampling |
| 过早抽象 | M1 先把一条链路写直，M2 再抽接口 |

---

## 9. 每阶段的自测方式

每个 `docs/m*-*.md` 末尾都有 5~8 道题，回答得出来再往下走。
如果某题答不上来，说明那部分只是"跑通了代码"，没有真正理解。
