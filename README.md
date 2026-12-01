# 知源 · KnowSource

**企业知识库 Agent 工作台** —— 让知识回答有据可依：RAG 检索、可控 Agent 工作流、
人工审批、跨会话记忆。

用一个**真实可落地**的工程，把 AI 应用开发的核心知识点串起来学：
`RAG` · `Agent` · `LangChain` · `LangGraph` · `LangSmith` · `Function Calling` · 工程化。

> 不是玩具 demo：有真实数据库（Postgres + pgvector）、文档摄取管线、人工审批、
> 评估集、可观测性、Docker 一键启动。学完能直接迁移到工作里。

## 学什么（知识地图）

| 知识点 | 在本工程里的落点 | 里程碑 |
|---|---|---|
| LangChain 核心组件 | loader / splitter / embeddings / vectorstore / retriever / LCEL / `create_agent` / middleware | M1、M3 |
| RAG 全链路 | 解析→分块→嵌入→入库→混合检索→重排→引用→评估 | M1、M2 |
| Function Calling | Pydantic 工具 schema、`bind_tools`、并行调用、参数校验、错误回传重试、结构化输出 | M3 |
| Agent | 工具选择循环、ReAct 思路、middleware（摘要/审批/PII） | M3 |
| LangGraph | StateGraph、条件边、Checkpointer 持久化、`interrupt` 人工审批、流式、多轮记忆 | M4、M5 |
| LangSmith | 全链路 trace、数据集评测、Prompt 版本实验、线上监控 | M1→M6 |
| 工程化 | 分层架构、配置管理、pytest、ruff、Docker、CI、健康检查、成本统计 | 全程 |

## 当前进度

- [x] **M0 工程骨架**：配置 / 模型接入层 / LangSmith 接入 / FastAPI / 冒烟脚本 / 测试 / Docker
- [x] **M1 文档摄取与最小可用 RAG**：PDF/MD/TXT→中文分块→Qwen 嵌入→pgvector→检索→带引用回答（实测通过）
  - 讲解：[docs/m1-rag.md](docs/m1-rag.md)
- [x] **M2 RAG 调优与评估**：BM25 + 向量 RRF 混合检索、gte-rerank 重排、50 题评估集、LangSmith 三组实验
  - 讲解：[docs/m2-tuning.md](docs/m2-tuning.md) · 评估集：[data/eval/](data/eval/README.md)
- [x] **M3 工具化与 Agent**：三个工具（检索/查订单/建工单）、`create_agent` + middleware、多轮 CLI
  - 讲解：[docs/m3-agent.md](docs/m3-agent.md)
- [x] **M4 LangGraph 工作流**：状态图（检索-评分-改写）、Postgres Checkpointer、人工审批、SSE 流式
  - 讲解：[docs/m4-graph.md](docs/m4-graph.md)
- [x] **M5 记忆与多轮**：短期对话压缩（摘要 + RemoveMessage）、长期偏好（LangGraph Store，跨会话）
  - 讲解：[docs/m5-memory.md](docs/m5-memory.md)
- [x] **M6 产品化收官**：Streamlit 前端（流式/引用/审批/记忆管理）、运行指标、CI 与检索门禁、轻量鉴权
  - 讲解：[docs/m6-product.md](docs/m6-product.md)
- [x] **M6.5 后台管理台（可选扩展）**：知识库管理（列表/删除/摄取）、记忆管理、工单状态、运行指标、离线门禁
  - 入口：`make admin`（http://127.0.0.1:8502）

详细设计见 [docs/ROADMAP.md](docs/ROADMAP.md)；每阶段的讲解见 `docs/m*-*.md`。

## 快速开始（5 分钟）

前置：Python 3.12+、[uv](https://docs.astral.sh/uv/)、Docker。

```bash
# 1. 安装依赖（uv 会自动使用 .python-version 里的 3.12）
uv sync

# 2. 准备配置
cp .env.example .env
#    然后编辑 .env，至少要填：
#    DEEPSEEK_API_KEY=sk-...          # LLM
#    DASHSCOPE_API_KEY=sk-...         # Embedding + Rerank（阿里云百炼）
#    LANGSMITH_API_KEY=lsv2_pt_...    # 可观测性（可选，但没有它就少了一半收获）

# 3. 起数据库
make db-up

# 4. 冒烟测试：一条命令检查环境 / Key / 连通性 / trace
make smoke

# 5. 摄取样例知识库（7 个文件 → 15 个块，消耗少量 embedding 费用）
make ingest

# 6. 问一个问题，看引用
make ask Q="退款几天到账？"

# 6.5 看一眼检索全过程（向量/BM25/融合/重排各阶段名次）
uv run python -m app.scripts.ask "充电宝保修多久？" --explain

# 6.6 跑一次评估（10 题 × 3 种检索策略，约 1 分钟）
make eval

# 6.7 试试会"办事"的 Agent（查订单 / 建工单 / 知识库问答）
uv run python -m app.scripts.chat "订单 A123 到哪了？"
uv run python -m app.scripts.chat "充电宝保修多久？"
uv run python -m app.scripts.chat "订单 A123 收到有划痕，帮我建工单换货"
make chat    # 交互式多轮（M3 Agent）

# 6.8 记忆（M5）：让 Agent 记住偏好/画像，跨会话生效
uv run python -m app.scripts.graph_chat "记住：我的常用订单号是 A123，回答尽量简短" --user u-demo
uv run python -m app.scripts.graph_chat "我的订单到哪了" --user u-demo      # 新会话，不再给订单号
uv run python -m app.scripts.graph_chat --memories --user u-demo            # 查看记忆
make eval-memory                                                             # 记忆效果评估 3 场景

# 6.9 图工作流（M4）：检索/评分/审批/断点续跑 + SSE 流式
make chat-graph
uv run python -m app.scripts.graph_chat "订单 C789 已签收，音箱有划痕，帮我建工单" --json
# 输出 interrupted + pending_action；然后：
uv run python -m app.scripts.graph_chat --approve --thread <thread_id>
# 或起 API 用 /v1/chat/stream 看逐字输出

# 6.10 前端（M6）：Streamlit 界面（流式输出 / 引用卡片 / 审批按钮 / 记忆管理 / 运行指标）
make api      # 终端 A：后端
make ui       # 终端 B：前端 → http://127.0.0.1:8501
make admin    # 终端 C：管理台 → http://127.0.0.1:8502

# 7. 打开 API 文档 http://127.0.0.1:8000/docs（/v1/metrics 看延迟与 token 用量）
make api

# 8. 提交前质量门禁：lint + 离线测试 + 检索质量门禁
make ci
```

**没有 API Key 也能学**：`.env` 里设置 `LLM_PROVIDER=fake`、`EMBEDDING_PROVIDER=fake`，
M0/M1 的链路（分块、入库、检索、trace 结构）全部可以在本地跑通，不花一分钱。

## 示例知识库（开箱可问）

`data/fixtures/sample_kb/` 里有 7 个文件（5 个 Markdown + 1 个 TXT + 1 个 3 页 PDF），
覆盖三类真实场景：电商客服（退款/发票/物流/会员）、产品手册（音箱/充电宝）、行政制度（差旅报销）。

可以拿这些问题试：

| 问题 | 考察点 |
|---|---|
| 退款几天到账？ | 表格型信息 + 多条件 |
| 充电宝保修多久？ | PDF 解析 + **页码引用** |
| 差旅住宿标准是多少？ | 长文档 + 分档信息 |
| 发票多久内可以开？ | 时效类问题 |
| 公司年会什么时候开？ | **知识库没有 → 应该拒答**（测幻觉） |

> 最后一个问题很重要：RAG 不怕"答不出"，怕"编出来"。M2 的评估集会专门测这一类。

## 界面（M6）

```bash
make api   # 终端 A
make ui    # 终端 B → http://127.0.0.1:8501
```

界面能力（对应后端的真实能力，不是假 UI）：

- **流式输出**：消费 `/v1/chat/stream`，逐字渲染 + 实时显示执行到哪个节点；
- **引用卡片**：每条回答可展开来源（文件/页码/块号/相关度/原文片段）；
- **人工审批**：建工单等写操作会显示"待审批动作 + 参数"，点批准/拒绝后继续；
- **长期记忆管理**：侧边栏查看 / 删除当前用户的记忆；
- **运行指标**：请求量、P95 延迟、token 用量、路由分布（来自 `/v1/metrics`）。

> 说明：截图略（本工程用 `make ui` 本地运行即可看到）；前端只依赖后端 HTTP API，
> 换成 Next.js/Vue 也是同一套接口。

## 常用命令

| 命令 | 作用 |
|---|---|
| `make smoke` | 环境 + 配置 + 连通性检查 |
| `make api` | 启动 FastAPI（热重载） |
| `make ingest` / `make ingest-raw` | 摄取示例知识库 / 摄取 `data/raw` 里自己的文档 |
| `make ask Q="问题"` | 基于知识库问答（带引用） |
| `make retrieve Q="问题"` | 只检索不生成，不花 token |
| `make chat` | M3 Agent（模型自主决定调工具） |
| `make chat-graph` | M4 图工作流（检索→评分→审批→续跑，SSE 流式） |
| `make eval-memory` | M5 记忆效果评估（画像召回/偏好遵循/用户隔离） |
| `make ui` | M6 Streamlit 前端（http://127.0.0.1:8501） |
| `make admin` | M6.5 Streamlit 管理台（知识库/记忆/工单/指标/门禁，http://127.0.0.1:8502） |
| `make eval-gate` | M6 离线检索门禁（BM25，不花 token，CI 用） |
| `make ci` | lint + 测试 + 门禁（提交前跑一遍） |
| `make stats` | 查看知识库块数 / 模型 / 分块参数 |
| `make eval` | 快速评估（10 题 × vector / hybrid / hybrid_rerank） |
| `make eval-full` | 全量评估（50 题 × 3 种策略） |
| `make eval-hard` | 困难子集评估（口语化改写 / 跨文档 / 不可回答） |
| `make eval-push` | 全量评估并推送三组实验到 LangSmith |
| `make eval-sync` | 只把评估集同步到 LangSmith |
| `make db-up` / `make db-down` / `make db-reset` | 起停数据库 / 清库重来 |
| `make db-psql` | 进 psql 手查向量表（学习检索原理最有用的命令） |
| `make test` | 跑单元测试（默认离线，不调 API） |
| `make lint` / `make fmt` | 代码检查 / 自动格式化 |
| `make check` | lint + test，提交前跑一遍 |
| `GET /v1/metrics` | 请求量 / P50-P95 延迟 / token 用量 / 路由分布 |

## 部署（Docker Compose，全容器化）

一个镜像同时承载 API 与 Streamlit，`docker-compose.yml` 编排三个容器（端口只绑 `127.0.0.1`，由宿主 nginx 对外）：

| 服务 | 说明 | 本机端口 |
|---|---|---|
| `db` | Postgres 17 + pgvector，数据在 `pgdata` 卷 | `127.0.0.1:5434` |
| `api` | FastAPI：问答 / SSE / 审批 / 指标 | `127.0.0.1:8000` |
| `ui` | Streamlit（`baseUrlPath=knowsource`），容器内调 `http://api:8000` | `127.0.0.1:8501` |

```bash
cp .env.example .env      # 填模型 Key；容器里的 DATABASE_URL 用 db:5432
docker compose up -d --build
docker compose exec api /app/.venv/bin/python -m app.scripts.ingest data/fixtures/sample_kb
```

对外只需在现有 443 `server {}` 里加一条二级路径（完整片段见 `deploy/nginx/`）：

```nginx
location = /knowsource { return 301 /knowsource/; }
location /knowsource/ {
    proxy_pass http://127.0.0.1:8501;   # 不要带结尾 /
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection $connection_upgrade;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header Origin $http_origin;
    proxy_read_timeout 3600s;
}
```

线上示例：<https://ravooo.cn/knowsource/>

国内服务器访问 Docker Hub 超时，可先把基础镜像 retag 成标准名再构建：

```bash
docker tag docker.m.daocloud.io/library/python:3.12-slim python:3.12-slim
docker tag docker.m.daocloud.io/pgvector/pgvector:pg17 pgvector/pgvector:pg17
```

## 目录结构

```
.
├── pyproject.toml            # 依赖 + ruff/pytest 配置
├── Dockerfile                # 运行镜像（API 与 UI 共用，含 Streamlit 依赖）
├── docker-compose.yml        # 三容器编排：db + api + ui
├── deploy/nginx/             # 二级路径反代示例（/knowsource/）
├── infra/init.sql            # 建 vector 扩展
├── docs/
│   ├── ROADMAP.md            # 全景设计：架构、里程碑、每阶段验收标准
│   ├── m0-bootstrap.md       # M0 讲解 + 自测题
│   └── m1-rag.md … m6-product.md   # M1–M6 分阶段讲解（含自测题）
├── src/app/
│   ├── metrics.py            # M6 运行指标（延迟分位数 / token 用量 / 路由分布）
│   ├── frontend_client.py    # M6 前端 API 客户端（SSE 解析可单测）
│   ├── config.py             # 配置唯一入口（SecretStr 打码、能力判断）
│   ├── errors.py             # 异常分层（配置错误 vs 业务错误）
│   ├── bootstrap.py          # 启动初始化（日志 + LangSmith）
│   ├── observability.py      # LangSmith 接入 + 本地 trace 打印
│   ├── llm.py                # LLM 工厂（DeepSeek / fake）
│   ├── embeddings.py         # Embedding 工厂（Qwen / fake）
│   ├── rerank.py             # Rerank 适配器（DashScope 原生 API）
│   ├── health.py             # 数据库 / pgvector 探活
│   ├── api/routes.py         # HTTP 路由（薄层）
│   ├── main.py               # FastAPI 入口
│   ├── scripts/              # smoke / ingest / ask / eval / chat 五个 CLI
│   ├── rag/                  # M1 + M2
│   │   ├── loader.py         #   PDF/MD/TXT 解析，保留 source/page/hash
│   │   ├── splitter.py       #   中文递归分块
│   │   ├── store.py          #   pgvector 封装（确定性 ID / 增量删除 / 检索 / 统计）
│   │   ├── bm25.py           #   jieba 分词 + BM25 关键词检索（内存索引）
│   │   ├── fusion.py         #   RRF 融合（只看名次，不看分数尺度）
│   │   ├── retriever.py      #   三种策略编排：vector / hybrid / hybrid_rerank
│   │   ├── prompts.py        #   RAG prompt + 引用编号
│   │   └── pipeline.py       #   ingest_path / retrieve / answer
│   ├── memory/               # M5 长期记忆
│   │   └── store.py          #   LangGraph Store 封装（按 user_id 隔离）
│   ├── graph/                # M4 LangGraph 工作流
│   │   ├── state.py          #   图状态（messages/route/retrieved/steps）
│   │   ├── routing.py        #   LLM 路由 / 相关性评分 / query 改写
│   │   ├── nodes.py          #   7 个节点（含上下文注入、引用校验）
│   │   ├── build.py          #   StateGraph 组装 + 条件边（改写重查循环）
│   │   ├── checkpoint.py     #   Postgres/AsyncPostgres checkpointer
│   │   └── service.py        #   start / resume / stream / get_thread
│   ├── agent/                # M3 Agent 层
│   │   ├── business.py       #   模拟业务后台：订单 / 工单（可注入替身）
│   │   ├── tools.py          #   三个工具 + Pydantic 参数契约
│   │   ├── prompts.py        #   system prompt（工具路由规则）
│   │   └── assistant.py      #   create_agent + middleware + run_turn
│   └── eval/                 # M2 评估层
│       ├── metrics.py        #   纯函数指标（命中/召回/MRR/覆盖/引用/拒答）
│       ├── dataset.py        #   评估集加载与严格校验
│       └── runner.py         #   批量执行 + LangSmith evaluator
├── frontend/
│   ├── streamlit_app.py      # M6 Streamlit 用户界面
│   └── admin_app.py          # M6.5 Streamlit 管理台
├── .github/workflows/ci.yml  # M6 CI：ruff + pytest + 检索门禁
├── tests/                    # 91 个测试，默认离线
└── data/
    ├── raw/                  # 放你自己的文档
    ├── eval/                 # 评估集：qa.jsonl（50 题）+ qa_hard.jsonl（12 题困难子集）
    ├── fixtures/business/    # 模拟订单数据（Agent 工具用）
    └── fixtures/sample_kb/   # 示例知识库（电商客服/产品/行政三类文档）
```

## 环境变量

全部见 [.env.example](.env.example)。几个容易踩的点：

- `LANGSMITH_TRACING=true` 必须配合 `LANGSMITH_API_KEY`，否则只会在本地跳过追踪，不报错。
- `DASHSCOPE_BASE_URL` 是 **OpenAI 兼容模式**（`.../compatible-mode/v1`），embedding 用它；
  rerank 走 **原生模式**（`.../api/v1`），两者不要混。
- 数据库端口故意用 **5434**，避免和你本机已有的 Postgres 冲突。

## 常见问题

**`uv sync` 报 Python 版本不对？**
项目要求 3.12–3.14，`uv` 会按 `.python-version` 自动下载 3.12，不要用系统的 3.14 直接 pip install。

**`make smoke` 说数据库连不上？**
先 `make db-up`，再 `docker compose ps` 看健康状态；端口冲突就改 `docker-compose.yml` 和 `.env` 里的 `DATABASE_URL`。

**LangSmith 网页上看不到 trace？**
① 确认 `.env` 三个变量齐全；② **确认区域端点**：`smoke` 里有一项"LangSmith 上报"，
如果报 `403 Forbidden`，几乎一定是 Key 的区域和端点不匹配：
US=`https://api.smith.langchain.com`，EU=`https://eu.api.smith.langchain.com`，
APAC=`https://apac.api.smith.langchain.com`，在 `.env` 里设 `LANGSMITH_ENDPOINT`。
（本项目实测就踩过：Key 是 APAC 的，默认发到 US → 403，trace 全部静默丢失。）
③ trace 有 1~2 分钟入库延迟；④ 确认 `LANGSMITH_PROJECT` 是同一个项目名。

**DashScope 报 `input must be string`？**
这是 `OpenAIEmbeddings` 默认发送 token 数组导致的，本工程已在 `embeddings.py` 里用
`check_embedding_ctx_length=False` 修掉，换其他国产 embedding 时也要注意这一点。
