# M1 · 文档摄取与最小可用 RAG 讲解

> 目标：**扔进一份文档，问出答案，并告诉用户"答案出自哪一页哪一段"。**
> M1 不追求"答得好"，追求的是**链路正确 + 可溯源**。M2 才开始调质量。

---

## 1. 验收：你现在应该能做到

```bash
make ingest                      # 摄取 data/fixtures/sample_kb（7 个文件 → 15 个块）
make ask Q="退款几天到账？"       # 回答 + 引用 [2]
make ask Q="充电宝保修多久？"     # 引用到 PDF 第 3 页
make retrieve Q="发票多久内可以开" # 只看检索，不花 token
make stats                       # 15 块 / 7 个文件 / text-embedding-v4
```

真实运行结果（本项目实测）：

```
回答（deepseek-chat · 2060 ms）
退款到账时间取决于支付渠道：微信支付和支付宝为 1~3 个工作日，银行卡为 3~7 个工作日，
商城余额为实时到账 [2]。
在到账之前还有两个环节：
1. 客服在收到退货申请后 24 小时内完成审核 [2]；
2. 仓库签收退货并验收合格后，3 个工作日内发起退款 [2]。
✓ 引用编号有效：[2]
```

注意 `[2]` 不是模型编的，是我们检索到的第 2 个片段；它的 `source / page / chunk_index`
来自数据库元数据，模型只负责输出编号。

---

## 2. 数据流

```
离线（摄取）
  data/fixtures/sample_kb/*.md|*.txt|*.pdf
      │ loader：解析 + 保留 source/title/page/doc_hash
      ▼
  Document（一页/一文件一个）
      │ splitter：中文递归分块 + 重叠 + chunk_index
      ▼
  chunk（约 800 字/块）
      │ embeddings：Qwen text-embedding-v4 → 1024 维向量
      ▼
  Postgres + pgvector（langchain_pg_embedding）

在线（问答）
  问题 ──embed──▶ 向量 ──cosine──▶ top_k 片段 ──拼编号──▶ DeepSeek ──答案+[n]──▶ 回填来源
```

---

## 3. 五个关键决策

### 决策 1：解析阶段就要保留溯源元数据

`loader.py` 给每个 `Document` 打上：

| 字段 | 用途 |
|---|---|
| `source` | 相对路径，引用里展示、按文件删除时用 |
| `title` | 一级标题或文件名，比路径更可读 |
| `page` | PDF 页码（从 1 开始），让引用能精确到页 |
| `doc_hash` | 文件内容 sha256，增量更新用 |
| `ingested_at` | 审计：这份内容是什么时候进库的 |

**如果这里不存，后面任何一层都补不回来。** 很多 RAG demo 在这一步偷懒，
结果引用只能显示"来自知识库"，用户无法核对，等于没有引用。

### 决策 2：中文必须自定义分隔符

`RecursiveCharacterTextSplitter` 默认分隔符是英文习惯：`\n\n`、`\n`、`. `、` `。
中文长句里没有空格、句号后也不带空格，于是整段被当成"不可切"，一个块塞进几百字。

```python
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "：", "，", ",", " ", ""]
```

这是本项目里最便宜、收益最大的一个改动，也是中文 RAG 最常见的隐蔽坑。

### 决策 3：chunk_size / overlap 是权衡，不是魔法数

- 太小（<300）：语义不完整，"退款 7 天"被切碎；
- 太大（>1200）：一个块混多个主题，向量被平均，检索不精准；
- overlap 取 chunk_size 的 10%~20%，防止关键句正好落在切口。

本工程默认 `800 / 120`，对"制度/手册"类文档是个稳妥起点。
**M2 会用评估集对比 400/800/1200 三档**，用数据决定，而不是凭感觉。

另一个细节：`chunk_index` 按**单个文件内**重新编号。这样引用能写成
"《退款政策》第 2 段"，全局编号对用户没有意义。

### 决策 4：增量摄取必须"先删后写"

`ingest_path()` 的判断顺序：

```
文件 hash 没变          → 跳过（不花 embedding 费用）
文件 hash 变了 / 强制   → 按 source 删除旧块 → 写新块
```

**为什么必须删**：如果只追加不删，同一份制度改了条款后，旧块和新块会同时躺在库里。
用户问"退款几天"，可能同时命中"7 天"和"15 天"两个版本——这是 RAG 最典型的脏数据事故，
而且很难从答案里看出来。

删除用的 SQL（LangChain 的 PGVector 没提供按元数据删除，我们用 SQL 补）：

```sql
DELETE FROM langchain_pg_embedding
WHERE collection_id = :collection_id
  AND cmetadata->>'source' = :source
```

### 决策 5：引用编号由"数据"决定，不由模型生成

模型很容易编造"根据《退款政策》第 3 页"——文件名和页码它根本看不到。
所以我们把上下文编号成 `[1] [2] ...`，prompt 只要求模型输出编号，
真实来源由 `pipeline.answer()` 根据编号回填。

对应地，`AnswerResult.citation_valid` 会校验"模型引用的编号是否超出范围"。
M4 会再加一层：**引用校验节点**，检查引用的片段是否真的支持该结论。

> 原则：凡是能从数据里确定的事实，不要让模型生成。

---

## 4. 代码导读

| 文件 | 关键点 |
|---|---|
| `rag/loader.py` | 格式分发、GB18030 回退、PDF 按页、`doc_hash` 增量依据、目录批量容错 vs 单文件报错 |
| `rag/splitter.py` | 中文分隔符、`add_start_index`、`chunk_index` 按文件编号、丢掉过短块 |
| `rag/prompts.py` | 四条约束（只用资料/标引用/可说不知道/不编细节）、上下文编号与截断、引用抽取 |
| `rag/store.py` | 懒加载 Engine（API 无 DB 也能启动）、按 source 删除、距离→相关度转换、统计 |
| `rag/pipeline.py` | `ingest_path`（增量+容错）、`retrieve`（不调 LLM）、`answer`（检索→拼装→生成） |
| `rag/models.py` | 内部 dataclass，与 API 边界模型解耦 |
| `scripts/ingest.py` / `ask.py` | CLI 外壳；`--retrieve` / `--offline` / `--stats` 是学习利器 |
| `api/routes.py` | `/v1/query`、`/v1/retrieve`、`/v1/ingest`（限制 data/ 目录）、`/v1/stats` |

---

## 5. 数据库里到底长什么样

```bash
make db-psql
```

```sql
-- 一共多少块
select count(*) from langchain_pg_embedding;

-- 按文件看块数（增量更新后应该稳定，不会膨胀）
select cmetadata->>'source' as source, cmetadata->>'page' as page, count(*)
from langchain_pg_embedding
group by 1, 2 order by 1, 2;

-- 看一眼某个块的内容和元数据
select left(document, 80), cmetadata
from langchain_pg_embedding
where cmetadata->>'source' like '%退款%'
limit 2;

-- 直接算一次向量相似度（SQL 层面理解检索）
-- 注意：这里的向量只是示例，实际用 pgvector 的 <=> 余弦距离运算符
select cmetadata->>'source', left(document, 40)
from langchain_pg_embedding
order by embedding <=> (select embedding from langchain_pg_embedding limit 1)
limit 3;
```

---

## 6. 自测题

<details>
<summary>Q1：为什么 PDF 要"一页一个 Document"，而不是整本一个？</summary>

因为引用要精确到页。一页一个 Document，`page` 元数据会跟着分块传下去，
答案可以标注"手册第 3 页"；整本一个的话，页码信息在切块时就丢了。
代价是同一页内容可能被切到多个块（本工程 PDF 页短，实际一页一块）。
</details>

<details>
<summary>Q2：`doc_hash` 存在的意义是什么？如果只比较文件修改时间会怎样？</summary>

`doc_hash` 是内容哈希，判断"内容是否变化"，用于增量摄取跳过未变文件、省 embedding 费用。
用 mtime 的问题：`git checkout`、复制文件、编辑器保存都可能改 mtime 但内容没变，
会造成无意义的重新嵌入；反过来某些同步工具也可能保留 mtime 但内容变了，导致漏更新。
内容哈希是唯一可靠的判断。
</details>

<details>
<summary>Q3：为什么"先删后写"不能改成"只写不删"或"先写后删"？</summary>

只写不删：新旧版本块并存，检索可能同时命中矛盾内容，答案不可信。
先写后删：中间态有一段时间新旧并存，且如果删除失败会留下重复块（写成功、删失败）。
先删后写：删除失败会直接报错，旧块还在但不会产生重复；删除成功的窗口内暂时查不到该文件，
在离线摄取场景可以接受。**一致性优先于可用性**，这里选先删后写。
</details>

<details>
<summary>Q4：`chunk_overlap` 越大越好吗？</summary>

不是。overlap 的作用是防止关键句正好落在切口，但代价是：① 存储和 embedding 费用增加；
② 检索时相邻块高度相似，top_k 里可能挤占其他主题的名额（多样性下降）；
③ 拼给 LLM 的上下文里出现重复内容，浪费 token。
一般取 chunk_size 的 10%~20%，用评估集验证。
</details>

<details>
<summary>Q5：为什么 embedding 换模型后必须换 collection 或重建表？</summary>

pgvector 的列定义是 `vector(1024)`，维度是建表时固定的。新模型如果是 1536 维，
插入会直接报维度不匹配；即使维度相同，不同模型的向量空间也不兼容（同一个向量在
A 模型空间里相似，在 B 空间里没有意义），混用会让检索结果完全错乱。
工程做法：collection 名带模型标识（如 `kb_default__v4_1024`），换模型就换集合。
</details>

<details>
<summary>Q6：`answer()` 为什么把 temperature 设成 0？</summary>

RAG 的答案应该由检索到的资料决定，模型只需要"忠实转述 + 组织语言"，
不需要创造性。temperature 越高，越容易自由发挥、编造细节，且同一问题两次答案不一致，
无法做评估对比。创作类任务才需要高温度。
</details>

<details>
<summary>Q7：`citation_valid=True` 能证明引用是对的吗？</summary>

不能。它只证明"模型输出的编号在范围内"，不能证明"该编号的片段真的支持这个结论"。
模型完全可能引用 [1] 但内容来自 [3]，或者过度概括。
真正的引用校验需要 LLM 逐条判断（M4 的引用校验节点）或人工抽检。
这是一个很重要的认知：**校验分层次，别把"格式合法"当成"事实正确"**。
</details>

<details>
<summary>Q8：如果用户问一个知识库里没有的问题，现在的系统会怎样？怎么改进？</summary>

现在：向量检索总会返回 top_k（哪怕相关度很低），模型被要求"资料不足就说不知道"，
所以可能正确拒答，也可能基于不相关片段硬答。
改进方向：① 设置相关度阈值，低于阈值直接返回"知识库中没有相关信息"；
② 先让模型判断"资料是否足够"（self-RAG 的 relevance grading），不通过就重写 query 再检索；
③ 在评估集里加入"不可回答"类问题，专门测拒答率。这三件事会在 M2/M4 做。
</details>

---

## 7. 踩坑记录（本项目真实踩到的）

| 现象 | 原因 | 解决 |
|---|---|---|
| LangSmith 一直 403 Forbidden，但 Key 看起来正常 | Key 是 **APAC 区域**，却发到了 US 端点 | `.env` 设 `LANGSMITH_ENDPOINT=https://apac.api.smith.langchain.com`；smoke 现在会主动检查并提示 |
| PDF 提取出的文字是 `⽤户⼿册`（部首变体）、夹大量空格 | cupsfilter/字体子集导致提取出 CJK 兼容字符 | 真实世界常态：语义检索仍可用，但 BM25 精确匹配会受影响；M2 会加归一化 |
| 换 embedding 模型后写入报维度错误 | pgvector 列维度建表时固定 | 换 collection 名或删表重建 |
| 离线假向量和真实向量混在一个 collection | 假向量是随机数，污染检索 | `--offline` 默认写 `kb_offline` 隔离 |
| 批量导入时一个坏文件让整个流程失败 | 没有区分"单文件"和"目录"的失败语义 | 单文件报错，目录逐文件容错并汇总 errors |
| 每次请求 new 一个 KnowledgeStore | 每次都建 SQLAlchemy Engine + 连接池 | 用 `lru_cache` 单例，engine 生命周期 = 进程 |

---

## 8. 下一阶段 M2 预告

M1 的检索只有"向量相似度"一档。M2 要回答一个更硬的问题：
**"怎么证明你的 RAG 变好了？"**

- 混合检索：向量 + BM25（jieba 分词）→ RRF 融合；
- rerank：`gte-rerank-v2` 对 top 50 重排；
- query 改写：多轮指代消解、同义词扩展；
- **评估集 50 题 + LangSmith 实验对比**（纯向量 / +BM25 / +rerank 三组）；
- 指标：召回率、上下文精度、忠实度、引用正确率。

到时候你会第一次用数据说话，而不是"感觉好多了"。
