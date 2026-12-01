# M6 · 产品化收尾：前端 / 可观测性 / 质量门禁 / CI

> 前五个阶段解决"能不能做对"，M6 解决"能不能交付"：
> 有界面、有指标、有回归门禁、有一键启动、有安全边界。

---

## 1. 现在交付了什么

| 模块 | 内容 |
|---|---|
| **Streamlit 前端** | `frontend/streamlit_app.py`：对话、SSE 逐字输出、引用卡片、执行路径、审批按钮、长期记忆管理、运行指标 |
| **API 客户端** | `src/app/frontend_client.py`：HTTP/SSE 封装（可单元测试，UI 只负责展示） |
| **运行指标** | `src/app/metrics.py` + `GET /v1/metrics`：请求量、P50/P95 延迟、token 用量、路由分布 |
| **质量门禁** | `src/app/scripts/eval_gate.py`：离线 BM25 检索评估，低于阈值 CI 失败 |
| **CI** | `.github/workflows/ci.yml`：ruff + pytest（全离线）+ 门禁 |
| **轻量鉴权** | `API_ACCESS_KEY` 配置后，写接口要求 `X-API-Key` |
| **后台管理台** | `frontend/admin_app.py`（`make admin`）：知识库 / 记忆 / 工单 / 指标 / 门禁 |
| **一键命令** | `make ui` / `make admin` / `make ci` / `make eval-gate` |

---

## 2. 十分钟跑起来

```bash
# 1. 依赖与数据库
uv sync
make db-up

# 2. 配置 Key（DeepSeek / DashScope / LangSmith）
cp .env.example .env && vim .env

# 3. 摄取 + 冒烟
make ingest
make smoke

# 4. 起后端
make api        # http://127.0.0.1:8000/docs

# 5. 起前端（新终端）
make ui         # http://127.0.0.1:8501
```

前端里可以直接体验：问知识库问题（看引用卡片）、查订单、说"记住我的订单号是 A123"
（看侧边栏长期记忆）、让它建工单（点审批按钮）。

---

## 3. 前端设计要点

### 3.1 为什么用 Streamlit

学习工程要的是"能看见、能改、能演示"，不是像素级还原设计稿：
Streamlit 用几百行就能做出对话 + 侧边栏 + 按钮 + 指标卡，省下的时间放在 AI 逻辑上。
生产前端（Next.js/React）需要处理 SSE、状态管理、鉴权，那是另一门课。

### 3.2 流式渲染

`stream_chat()` 逐事件消费 SSE：

```
node  → 更新"⏳ 正在执行：route/retrieve/grade/agent"状态行
token → 追加文本并实时 markdown 渲染（带光标 ▌）
done  → 收尾，把答案/引用/路径写入历史
interrupted → 展示待审批动作 + 批准/拒绝按钮
```

**引用卡片**来自 `retrieved` 字段（source/page/chunk_index/score/text），
不依赖模型生成——和 M1 的原则一致：能从数据确定的，不让模型编。

### 3.3 审批交互

`st.session_state.pending` 保存待审批动作；批准/拒绝调用
`POST /v1/approvals/{thread_id}`，成功后 `st.rerun()` 刷新对话。
审批前不会产生副作用（后端已测）。

---

## 4. 可观测性：指标怎么算、为什么

### 4.1 延迟用 P50/P95，不用平均

平均值会被长尾掩盖：一次 rerank 超时 30s，平均只涨几百毫秒，但用户体验已经崩了。
所以滑动窗口 + 分位数：

```python
latency_ms: {"avg": 6195.0, "p50": 6195, "p95": 6195, "max": 6195, "samples": 1}
```

（首次调用只有 1 个样本，分位数等于平均值；跑多了才有意义。）

### 4.2 token 用量通过 callback 采集

LangChain 的 `on_llm_end` 回调能拿到 `usage_metadata`，挂在图调用 config 上，
**所有** LLM 调用（路由、评分、摘要、agent、工具循环）都会经过它：

```python
class UsageCollector(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        self.usage.add(_extract_usage(response))
```

### 4.3 实测：一道知识题的 token 花在哪

真实调用一次"退款几天到账？"（知识路由）：

```
requests: 1   routes: {knowledge: 1}
tokens: prompt=5576  completion=333  total=5909
```

拆开看：约 3 次 LLM 调用（路由分类 + 相关性评分 + 生成回答），
其中 5576 个 prompt token 里绝大部分是**检索到的 5 段资料**（800 字/块 + 重叠）。
这就是成本结构的真相：**RAG 的 token 大头是上下文，不是问题本身**。
优化方向：减小 top_k、父子块只给父块摘要、压 chunk_size——每一步都要用 M2 的评估集验证。

---

## 5. 质量门禁：让 CI 守住检索质量

### 5.1 为什么 CI 里用 BM25

CI 环境没有数据库、没有 API Key，也不该花 token。但代码改坏了不能只靠"感觉"。
BM25 是纯本地确定性计算：把 fixtures 文档按**生产同样的分块规则**切好，
建内存索引，对 46 道有标准来源的题算检索指标。

它测的正是 M2 里最容易改坏的三件事：**分块参数、分词逻辑、语料变更**。

### 5.2 实测与阈值

```
retrieval_hit    1.0000  >= 0.90 ✓
retrieval_recall 1.0000  >= 0.90 ✓
mrr              0.9783  >= 0.85 ✓
```

阈值留了余量（环境差异/依赖升级不会立刻红），但足以拦住"召回明显下滑"的改动。
调阈值必须在 PR 里写原因——门禁不是装饰。

### 5.3 CI 流水线

```yaml
- uv sync --frozen          # 锁定版本可复现
- uv run ruff check ...     # 代码规范
- uv run pytest -q          # 83 个离线测试（DB 相关的自动 skip）
- uv run python -m app.scripts.eval_gate   # 检索质量门禁
```

---

## 6. 安全边界（学习版）

| 风险 | 本工程做法 | 生产还需要 |
|---|---|---|
| 接口裸奔 | `API_ACCESS_KEY` + `X-API-Key` 校验写接口 | OAuth2/JWT、用户上下文、限流 |
| 越权查数据 | `user_id` 由调用方传入（学习简化） | 从 token 解出 user_id，不能由客户端指定 |
| 越权查记忆 | namespace 按 user_id 隔离 | 数据库级隔离 + 审计 |
| 路径穿越 | `/v1/ingest` 限制在 `data/` 目录 | 同样的白名单策略 |
| 敏感信息 | `PIIMiddleware` 脱敏 + 记忆写入规则禁止证件号 | 输出审核、字段级加密 |
| 危险动作 | `create_ticket` 必须人工审批 | 审批留痕、操作人绑定 |

**已知限制**（诚实标注，避免误用）：
- 业务后台（订单/工单）是内存 mock，跨进程不共享；
- 记忆与对话状态明文存在 Postgres；
- 没有多租户/角色权限；
- 前端没有登录态，`user_id` 是手动填的。

---

## 6.5 后台管理台（可选扩展）

用户端之外还有一个独立的管理台（`frontend/admin_app.py`，`make admin`，端口 8502），
**不直接连数据库/记忆库**，全部走管理 API——和用户端共用同一份校验逻辑：

| Tab | 能力 | 用到的接口 |
|---|---|---|
| 📊 总览 | 依赖健康、请求量、P95、token、路由分布、知识库概况 | `/health/ready`、`/v1/metrics`、`/v1/stats` |
| 📚 知识库 | 来源文件列表、按来源删除（同步失效 BM25 缓存）、触发摄取 | `GET/DELETE /v1/documents`、`POST /v1/ingest` |
| 🧠 记忆 | 按用户查看/删除/清空长期记忆 | `GET/DELETE /v1/memories/{user_id}` |
| 🎫 工单 | 工单列表、状态流转（待处理→处理中→已解决/已关闭） | `GET /v1/tickets`、`PATCH /v1/tickets/{id}` |
| 🧪 评估门禁 | 页面内跑离线 BM25 门禁（不花 token） | `POST /v1/admin/eval-gate` |

设计取舍：

- **管理台复用后端 API，而不是直连 DB**：权限、路径白名单、缓存失效逻辑只有一份；
- **管理接口和用户接口一样受 API Key 保护**（配置 `API_ACCESS_KEY` 后）；
- **已知限制**：工单是内存 mock（重启 API 即清空）；没有用户/租户管理、对话审计、评估历史
  ——这些属于真实业务后台，超出学习工程范围，但接口已按可扩展方式分层。

## 7. 踩坑记录

| 现象 | 原因 | 处理 |
|---|---|---|
| `/v1/metrics` 里 tokens 一直是 0 | `_record()` 只传了延迟和状态，忘了传 usage | 把 collector 的 usage 传给指标记录 |
| Streamlit 启动日志有 watchdog 提示 | 缺少可选依赖，不影响运行 | 忽略；生产可 `pip install watchdog` |
| 前端 SSE 收到事件但解析不出 | `data:` 后是 JSON 字符串，多行需要拼接 | `parse_sse_lines` 做纯函数解析并单测 |
| CI 里 74 个测试会不会连数据库 | 集成测试检测不到 DB 会 skip | 无 DB 也能全绿 |
| 门禁阈值定太松没意义 | 一开始定 hit>=0.85，实测 1.0 | 收紧到 0.90/0.90/0.85 |
| 前端流式回答变成一大段、列表和换行全丢（"已发货-商品：""2026-11-2814:02"粘连） | `message_text()` 给每个流式**分片**做了 `.strip()`，分片边界上的换行/空格被裁掉 | 新增 `message_delta_text()`（分片不裁剪），`_chunk_text` 改用它；补断言"分片拼接 == 原文"的回归测试 |
| 启动前端报 `ImportError: cannot import name 'frontend_client' from partially initialized module 'app'` | 入口文件叫 `frontend/app.py`，而 `streamlit run` 会把脚本目录插到 `sys.path[0]`，`from app import frontend_client` 找到的是 frontend/app.py 自己，遮住了已安装的 app 包 | 入口改名 `frontend/streamlit_app.py`；加 subprocess 回归测试模拟 sys.path 顺序；并把"AppTest 真正执行脚本"纳入测试（只 curl 首页不会执行脚本，之前漏掉了） |

---

## 8. 自测题

<details>
<summary>Q1：为什么延迟要报 P95 而不是平均值？</summary>

平均值会把长尾摊薄：99 次 200ms + 1 次 30s，平均只有 ~500ms，但那个用户已经流失了。
P95/P99 描述的是"最差的那部分体验"，更接近用户真实感受和告警需求。
LLM 应用尤其明显：rerank 超时、工具重试、长上下文都会制造长尾。
</details>

<details>
<summary>Q2：token 指标为什么用 callback 采集，而不是在业务代码里手动加？</summary>

一次图调用里有多次 LLM 调用（路由/评分/摘要/agent/工具循环），散落在不同模块；
手动加会导致漏记、口径不一致。callback 是 LangChain 的统一入口，
业务代码零侵入，和 LangSmith 采集 trace 是同一套机制。
代价：要理解回调生命周期（本工程在每次 invoke 时新建 collector）。
</details>

<details>
<summary>Q3：CI 门禁为什么用 BM25 而不是跑真实 RAG 评估？</summary>

真实评估需要数据库、Embedding/LLM Key、以及钱和时间，CI 不应该依赖这些；
而且模型输出有随机性，门禁会 flaky。
BM25 是确定性的本地计算，能覆盖"分块/分词/语料"这些最容易改坏的环节。
真实质量评估放在手动触发的 `make eval-full` 里，门禁只防回归。
</details>

<details>
<summary>Q4：为什么前端要单独一层 api_client，而不是 UI 里直接 httpx？</summary>

① SSE 解析逻辑可以被单元测试覆盖（UI 自动化测试成本高）；
② UI 只负责展示，协议细节可复用（换前端时这套说明仍有效）；
③ 以后加鉴权/重试/超时只需要改一处。
</details>

<details>
<summary>Q5：审批按钮点"拒绝"时，后端发生了什么？</summary>

前端调用 `POST /v1/approvals/{thread}`，decision=reject；
LangGraph 从 checkpoint 恢复，`Command(resume={"decisions":[{"type":"reject",...}]})`
让 HumanInTheLoopMiddleware 跳过工具执行，把拒绝原因作为 ToolMessage 交给模型；
模型生成"已取消"的回复，工单不会创建（已测试：tickets 数量不变）。
</details>

<details>
<summary>Q6：如果要把这个项目部署到生产，最缺哪三件事？</summary>

① **身份与权限**：user_id 不能由客户端传，要从登录态/令牌解出，并做 RBAC 与多租户隔离；
② **数据生命周期**：checkpoint/store 的 TTL、加密、备份、清理；
③ **稳定性**：限流、超时、熔断、降级、多实例一致性（进程内指标/内存 mock 后台都不行）。
另外还有真实工单系统对接、审计日志、评估门禁接入发布流程。
</details>

<details>
<summary>Q7：一道知识题消耗 5900 tokens，你会从哪里优化？</summary>

先拆结构：prompt 5576 / completion 333。prompt 大头是 5 段检索资料。
可选项：① 降 top_k 或加相关度阈值（质量可能下降，要用评估集验证）；
② 分块调小或父子块（只给父块摘要/子块定位）；③ rerank 后只保留 top 3；
④ 缓存高频问题的回答（语义缓存）。**每个优化都必须过 M2 的评估集**，
否则就是拿质量换成本。
</details>

<details>
<summary>Q8：怎么验证"前端 + 后端 + 审批"整条链路是通的？</summary>

① 后端层：83 个离线测试（含审批不产生副作用的断言）；
② API 层：curl `/v1/chat` → interrupted → `/v1/approvals` → completed；
③ 前端层：用 `streamlit.testing.v1.AppTest` 真正执行脚本并发一条消息（本项目实测：
   前端 → 真实后端 → 图工作流，返回 220 字回答 + 5 条引用，无异常）；
④ 端到端回归：把关键 API 流程写成脚本（本项目 `make smoke` + M3/M4 CLI 验证可复现）。
本工程已做到的：分层测试 + 真实手工验收；缺口是浏览器自动化（Playwright），属于后续扩展。
</details>

---

## 9. 全项目回顾

```
M0 工程骨架 ─ 配置/模型接入/可观测性/健康检查
M1 最小 RAG ─ 解析/分块/嵌入/pgvector/引用
M2 检索调优 ─ BM25+RRF/rerank/评估集/LangSmith 实验
M3 Agent   ─ 工具/function calling/middleware/离线测试
M4 工作流  ─ LangGraph/HITL 审批/断点续跑/SSE 流式
M5 记忆    ─ 短期压缩/长期 Store/记忆评估
M6 产品化  ─ 前端/指标/门禁/CI/安全边界
```

**能力覆盖**：RAG 全链路、Function Calling、Agent、LangGraph（状态图/条件边/checkpointer/interrupt/streaming）、
LangSmith（trace/评估/实验）、记忆、工程化（分层/测试/Docker/CI/监控/门禁）。

**继续深入的方向**：
- 真实文档语料 + 干扰项（把评估集难度提上来，见 M2 文档的饱和分析）；
- 多智能体（supervisor / 并行研究 Agent）；
- 语义缓存、成本路由（简单问题走小模型）；
- OpenTelemetry 替代进程内指标，接入 Grafana；
- 把 mock 业务后台换成真实系统 + 审计。
