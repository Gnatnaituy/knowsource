# M0 · 工程骨架讲解

> 目标：**在写任何 AI 逻辑之前，先把"能不能跑、跑到哪、出了错怎么查"这三件事解决掉。**
> 这个阶段的代码量不大，但决定了后面 5 个阶段会不会变成一坨。

---

## 1. 这个阶段到底在解决什么

新手最常见的翻车顺序是：先写 200 行 RAG 代码 → 跑不通 → 不知道是 Key 错了、
网络不通、还是分块/检索逻辑错了 → 开始到处加 print → 陷入泥潭。

M0 把这些失败点提前隔离掉了：

```
环境（Python/依赖）  →  make smoke 第 1 块
配置（Key 有没有）   →  make smoke 第 2 块
调用链（trace）      →  make smoke 第 3 块
外部服务（连通性）   →  make smoke 第 4 块
数据库（表/扩展）    →  make smoke 第 5 块 + /health/ready
```

后面每个阶段再出问题，**排查范围就只剩业务逻辑**。

---

## 2. 五个关键决策（以及为什么）

### 决策 1：可观测性放在最前面，而不是最后

大多数人把 LangSmith 当成"上线前再加的东西"。但 LLM 应用和传统后端最大的差别是：
**它的失败是"软"的**——不报错，只是答得不对；不抛异常，只是慢、贵、胡编。
没有 trace，你面对的是一个黑盒；有 trace，你能看到：检索召回了什么、prompt 拼成了什么、
模型返回了什么、花了多少 token、哪一步慢。

所以 M0 就把 LangSmith 接通，并且实现了一个**不依赖任何 Key** 的本地 trace 打印器
（`app/tracers.py`）。`make smoke` 里你看到的那棵树就是：

```
▶ chain: RunnableSequence
  ▶ chain: ChatPromptTemplate
  ✓ chain: ChatPromptTemplate (0 ms)
  ▶ chat: FakeListChatModel  messages=2
  ✓ chat: FakeListChatModel (0 ms)
  ▶ chain: StrOutputParser
  ✓ chain: StrOutputParser (0 ms)
✓ chain: RunnableSequence (1 ms)
```

在 LangSmith 网页上，这四层就是四个**嵌套的 run**，每个 run 都有输入、输出、耗时、token。
理解了这棵树，后面看 agent 的 trace（里面会多出 `tool` 分支）就不需要重新学。

### 决策 2：配置只有唯一入口，密钥永不裸奔

`app/config.py` 是唯一读环境变量的地方：

- 业务代码 `from app.config import get_settings`，绝不碰 `os.environ`；
- 密钥用 `SecretStr` 包起来，`print(settings)`、日志、异常栈里都只会出现 `**********`；
- `mask_secret()` 只露前 4 后 4 位，`/health` 和冒烟脚本都用它。

**这不是洁癖**：把 Key 打进日志、把 Key 打进报错截图发给同事，是真实发生过的事故。
另外 `Settings` 里还提供 `llm_configured()` 这类"能力判断"，让系统在缺 Key 时**降级而不是崩溃**——
这正是"没有 API Key 也能学 M0/M1"的实现基础。

### 决策 3：模型接入层 + 离线模式

`llm.py / embeddings.py / rerank.py` 三个工厂把 provider 差异收在一处。换模型只改 `.env`。
更关键的是每个工厂都有 **fake 分支**：

- `FakeListChatModel`：LangChain 自带的假聊天模型，接口与真模型一致；
- `DeterministicFakeEmbedding`：同样输入永远给同样向量，检索链路可跑通、可测试；
- rerank 没有 fake，就**优雅降级**为 None，调用方跳过重排。

好处：单元测试零成本、CI 不需要 Key、你随时能复现一条链路。
**这是"可测试的 AI 应用"和"只能手工点点看的 demo"之间的分界线。**

### 决策 4：用真正的 Postgres + pgvector，而不是内存向量库

Chroma/LanceDB 上手更快，但学不到真实工程的关键点：

- 向量和业务数据在一个库里 → 一条 SQL 就能看到 chunk 和它的向量是否匹配；
- 元数据过滤、事务、增量更新、迁移，都是真问题；
- 出问题能 `make db-psql` 直接查表，比看 SDK 文档快。

代价是要起 Docker（已封装成 `make db-up`）。另外**端口默认 5434**，因为 5433 常常被
本机其他 Postgres 占用——我们搭环境时就踩到了这个坑。

### 决策 5：DeepSeek 和 DashScope 用了两种不同接入方式

这本身就是一个知识点：

| 能力 | 接入方式 | 为什么 |
|---|---|---|
| DeepSeek 对话 | `langchain-deepseek` 的 `ChatDeepSeek` | 官方集成，还额外解析了 prompt cache 命中字段 |
| Qwen embedding | OpenAI 兼容模式 + `OpenAIEmbeddings` | 兼容接口直接复用，零适配 |
| Qwen rerank | DashScope **原生** HTTP 接口（`httpx` 手写） | 兼容模式不提供 rerank |

`embeddings.py` 里有一个必须记住的坑：`check_embedding_ctx_length=False`。
`OpenAIEmbeddings` 默认会把文本用 tiktoken 编成 token 数组再发送，而国产兼容接口
大多只收原始字符串，否则报 `input must be string`。

---

## 3. 代码导读

按"启动时发生什么"的顺序读，一次看懂：

| 文件 | 读它的理由 | 关键点 |
|---|---|---|
| `src/app/__init__.py` | 启动第一行 | `load_dotenv` 必须在任何 langchain/langsmith import 之前 |
| `src/app/config.py` | 配置唯一入口 | `SecretStr`、能力判断、`snapshot()` 打码 |
| `src/app/errors.py` | 异常分层 | 配置错误（启动期）vs 服务错误（运行期） |
| `src/app/bootstrap.py` | 启动初始化 | 日志 + LangSmith，CLI/API/pytest 三个入口复用 |
| `src/app/observability.py` | LangSmith 原理 | 环境变量驱动、零侵入；`console_tracer()` 原始 dump |
| `src/app/tracers.py` | callback 机制 | 自己实现 `BaseCallbackHandler`，把 run 树画出来 |
| `src/app/llm.py` | provider 抽象 | `ChatDeepSeek` 构造参数、温度、重试、超时 |
| `src/app/embeddings.py` | 兼容模式 | `check_embedding_ctx_length=False`、`chunk_size` |
| `src/app/rerank.py` | 无现成集成的适配 | 原生 HTTP、截断、错误信息带响应体 |
| `src/app/health.py` | 健康检查语义 | liveness vs readiness、pgvector 版本探测 |
| `src/app/api/routes.py` | HTTP 薄层 | `/health` 永远 200、`/health/ready` 依赖不通返 503 |
| `src/app/scripts/smoke.py` | 自检脚本 | 每个检查独立、失败不中断、结论可执行 |
| `tests/` | 可测试性 | 全部离线、不依赖 Key 和 DB |

---

## 4. 亲手验证（按顺序做，约 10 分钟）

```bash
# 1. 依赖与可编辑安装
uv sync

# 2. 起数据库（首次会拉镜像，约 1 分钟）
make db-up

# 3. 离线冒烟：不需要任何 Key
uv run python -m app.scripts.smoke --offline
#    预期：Postgres ✓ ok（能看到 pgvector 0.8.x），其他项 skip

# 4. 配置真实 Key
cp .env.example .env
#    填 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / LANGSMITH_API_KEY

# 5. 完整冒烟：会真实调用三个外部服务
make smoke

# 6. 起 API
make api
#    浏览器打开 http://127.0.0.1:8000/docs
#    GET /health/ready 应返回 200 和 pgvector 版本

# 7. 测试与静态检查
make check

# 8. 去 LangSmith 网页（smith.langchain.com）→ Projects → knowsource-dev
#    能看到刚才 smoke 产生的 trace，点进去看嵌套结构
```

**验收清单**

- [ ] `make smoke` 里 Postgres 显示 `PostgreSQL 17.x | pgvector 0.8.x`
- [ ] `/health/ready` 返回 200，`/health` 返回 200 且密钥是打码的
- [ ] `make check` 全绿（M1 之后共 33 个测试）
- [ ] LangSmith 上能看到至少一次 trace，且能展开看到 `chat` 子 run
- [ ] 能说清楚：为什么 `/health` 永远 200，而 `/health/ready` 会 503

---

## 5. 踩坑清单（我搭这套环境时真实遇到的）

| 现象 | 原因 | 处理 |
|---|---|---|
| `uv sync` 报 Python 版本不对 | 系统默认 3.14，部分轮子没跟上 | `.python-version` 锁 3.12，uv 自动下载 |
| 数据库 `password authentication failed for user "ai"` | 5433 端口被本机另一个 Postgres 容器占用 | 改用 5434，同步改 `docker-compose.yml` + `.env` |
| DashScope 报 `input must be string` | `OpenAIEmbeddings` 默认发 token 数组 | `check_embedding_ctx_length=False` |
| LangSmith 没收到 trace 但不报错 | `LANGSMITH_TRACING` 没设或 Key 没加载 | `app/__init__.py` 提前 `load_dotenv`；smoke 打印状态 |
| rich 报 `MarkupError` | 富文本标记写错（`[red bold]...[/bold]`） | 用 `[/]` 统一闭合，或 `markup=False` |
| 冒烟脚本一崩全崩 | 没有逐项 try/except | 每个 check 独立捕获，汇总结果 |
| LangSmith 一直 `403 Forbidden` | Key 是 APAC 区域，默认请求发到 US 端点 | `.env` 设 `LANGSMITH_ENDPOINT=https://apac.api.smith.langchain.com`；smoke 新增"LangSmith 上报"检查项主动暴露 |
| trace 看起来"开启了"但网页上没有 | SDK 上报失败是后台静默的，只打一行日志 | 不要相信 `LANGSMITH_TRACING=true`，要用 smoke 的真实 API 检查验证 |

---

## 6. 自测题

先自己答，再展开对照。答不上来的回读对应文件。

<details>
<summary>Q1：为什么 .env 必须在 app/__init__.py 里加载，而不是在 config.py 里？</summary>

因为 LangSmith / LangChain 是从 `os.environ` **直接读取**配置的，不经过我们的 `Settings`。
只要有任何模块在 `load_dotenv` 之前 import 了 langsmith 并触发了 tracing 初始化，
环境变量就会是空的。放在包初始化里，保证 `python -m app.*` 和 `uvicorn app.main:app`
都先执行加载。`override=False` 保证 CI 注入的变量优先。
</details>

<details>
<summary>Q2：`SecretStr` 和普通 str 的区别是什么？它防的是什么？</summary>

`SecretStr` 在 `repr()`/`str()` 时显示 `**********`，只有在显式调用
`.get_secret_value()` 时才返回明文。它防的是"密钥被无意写进日志、异常栈、`print(settings)`、
错误上报系统"。它**不防**恶意代码（进程内总能取到明文），也不防把 Key 发到第三方 API。
</details>

<details>
<summary>Q3：没有 API Key 时，为什么 M0/M1 还能跑？这对测试意味着什么？</summary>

因为工厂层提供了 fake 实现：`FakeListChatModel` 满足 `BaseChatModel` 接口，
`DeterministicFakeEmbedding` 满足 `Embeddings` 接口，链路里所有组件只依赖接口。
对测试意味着：绝大多数逻辑可以**离线、确定性、零成本**地验证，
只有"真实模型行为"需要少量集成测试（这些测试要么 mock，要么标记为需要 Key）。
</details>

<details>
<summary>Q4：`/health` 和 `/health/ready` 应该分别检查什么？为什么不能合并？</summary>

`/health`（liveness）只回答"进程还活着吗"，必须快、不依赖外部服务，否则数据库一抖
就被容器编排重启，反而放大故障。`/health/ready` 回答"我现在能接流量吗"，数据库不通
应该 503，让负载均衡把流量摘走。合并成一个会导致"依赖故障 → 实例被误杀 → 雪崩"。
</details>

<details>
<summary>Q5：向量检索和 BM25 各擅长什么？为什么 M2 要做混合检索？</summary>

向量检索擅长**语义相似**（"退款"↔"退货"），但对精确关键词、专有名词、编号（"订单 A123"、
"v2.3.1"）不敏感，且要求 embedding 质量。BM25 擅长**字面匹配**和长尾专有名词，但不理解同义。
两者融合（RRF 按排名倒数求和）能覆盖各自的盲区。M2 会用评估集量化这个提升，
而不是"感觉更好"。
</details>

<details>
<summary>Q6：为什么 rerank 只能对小候选集做，不能直接对全库做？</summary>

rerank 是 cross-encoder：把 `(query, document)` 拼起来过一次模型，精度高但**无法预计算索引**，
每个候选都要一次推理，成本随候选数线性增长。向量检索是 bi-encoder，可离线建 ANN 索引，
查询只算一次向量相似度。所以标准架构是"快速召回 top 50 → 精确重排 top 5"。
</details>

<details>
<summary>Q7：LangSmith 为什么能做到"业务代码零埋点"？代价是什么？</summary>

因为 LangChain/LangGraph 内部所有组件（Runnable、tool、graph 节点）都会在关键时机
触发 callback 事件；LangSmith 注册了一个全局 handler，读环境变量决定是否上报。
代价：① 只适用于 LangChain/LangGraph 生态，自己手写的 HTTP 调用要手动埋点；
② 上报是网络 I/O，量大时要注意采样和成本；③ 数据出境/合规问题（可自建 Enterprise 版）。
</details>

<details>
<summary>Q8：如果让你给这个项目加一个"引用必须可点击跳转原文档"的功能，你会改哪里？</summary>

不是改 prompt，而是改**数据链路**：M1 的 `loader` 要在元数据里保留 `source_path /
page / char_offset`；`answer()` 组装引用时把这些元数据带上；API 层返回结构化引用
（`{doc_id, title, page, snippet}`）；前端渲染成链接。prompt 只负责让模型输出"引用编号"，
真正的跳转信息来自元数据而不是模型生成——**凡是能从数据里确定的事实，不要让模型生成**。
</details>

---

## 7. 进入 M1 前的准备

1. 填好 `.env`，`make smoke` 全绿；
2. 准备 3～5 份真实文档放进 `data/raw/`（公司制度/产品手册/自己的笔记都行，
   **用你真正关心的内容**，学习动力完全不同）；
3. 在 LangSmith 上确认能看到 trace，试着点开一个 run 看它的输入输出；
4. 回答完上面 8 题（答不出 4 题以上就先重读一遍）。

然后告诉我"跑通了，进 M1"。M1 我们会做：
**文档解析 → 分块 → 嵌入 → 入库 → 检索 → 带引用的回答**，
并且你会第一次看到 `pgvector` 里真实的 chunk 和向量。
