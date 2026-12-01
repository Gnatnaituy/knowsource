"""BM25 关键词检索（中文用 jieba 分词）。

=== 为什么向量检索之外还要 BM25？ ===

| 场景 | 向量检索（语义） | BM25（字面） |
|---|---|---|
| "退款" ↔ "退货" 同义 | ✅ 能匹配 | ❌ 匹配不到 |
| 订单号 "A123"、型号 "XH-S1" | ❌ 容易漏 | ✅ 精确命中 |
| 专有名词、缩写、版本号 | 弱 | 强 |
| 长句语义相似 | ✅ | 弱 |

两者是**互补**的：一个靠语义，一个靠词频。所以工业界标准做法是"混合检索"，
用 RRF 把两个排名融合（见 fusion.py）。

=== 为什么 BM25 索引放在进程内存？ ===

BM25 需要全量语料算 IDF，无法像向量那样"只查索引"。这里的选择：
- 中小规模（< 几万块）：进程内 `rank_bm25` + jieba，简单、快、零额外基础设施；
- 大规模：应该上 Elasticsearch/OpenSearch，或 Postgres 全文索引（tsvector + 中文分词插件）。

本文件用"索引指纹（块数 + 最新摄取时间）"做缓存：数据没变就不重建索引，
摄取新文档后下一次查询自动重建。这个模式在真实项目里很常见。

=== 中文分词的坑 ===

BM25 本质是"词"级别的统计，中文没有空格，必须先分词。
- 用 `jieba.lcut_for_search`（搜索模式）：比默认模式切得更细，
  能同时保留"无理由退货"和"退货"这类子词，召回更好；
- 停用词要过滤（"的""了""是"这类词在所有文档里都出现，IDF≈0，只会增加噪声）；
- 分词质量直接决定 BM25 效果，这是中文 RAG 和英文 RAG 最大的差异之一。
"""

from __future__ import annotations

import logging
import re
from typing import Any

import jieba
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

# jieba 初始化时会打一堆日志，调成 WARNING
jieba.setLogLevel(logging.WARNING)

# 最小停用词表：中文高频虚词 + 英文常见词。真实项目会用更完整的词表。
_STOPWORDS = frozenset(
    [
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "及",
        "或",
        "有",
        "无",
        "不",
        "为",
        "对",
        "从",
        "到",
        "等",
        "请",
        "我",
        "你",
        "他",
        "她",
        "它",
        "吗",
        "呢",
        "啊",
        "吧",
        "这",
        "那",
        "就",
        "都",
        "也",
        "还",
        "又",
        "很",
        "更",
        "最",
        "会",
        "能",
        "可以",
        "一个",
        "我们",
        "你们",
        "他们",
        "什么",
        "怎么",
        "如何",
        "哪些",
        "多少",
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "is",
        "are",
        "be",
        "with",
        "as",
        "at",
        "by",
    ]  # noqa: SIM905
)

_TOKEN_RE = re.compile(r"^[\w\u4e00-\u9fff]+$")


def tokenize(text: str) -> list[str]:
    """中文分词 + 归一化 + 停用词过滤。

    保留数字和英文（型号/金额/编号恰恰是 BM25 最擅长的），过滤纯标点。
    """
    tokens: list[str] = []
    for token in jieba.lcut_for_search(text.lower()):
        token = token.strip()
        if not token or token in _STOPWORDS:
            continue
        if not _TOKEN_RE.match(token):
            continue
        tokens.append(token)
    return tokens


class BM25Index:
    """一个不可变的内存 BM25 索引。重建成本 O(N)，查询成本 O(N)（对小数据集可接受）。"""

    def __init__(self, documents: list[Document]) -> None:
        self._documents: list[Document] = []
        corpus: list[list[str]] = []
        for doc in documents:
            tokens = tokenize(doc.page_content)
            if not tokens:  # 全是标点/停用词的块没有检索价值
                continue
            self._documents.append(doc)
            corpus.append(tokens)

        self._bm25 = BM25Okapi(corpus) if corpus else None

    def __len__(self) -> int:
        return len(self._documents)

    def search(self, query: str, *, k: int = 20) -> list[tuple[Document, int, float]]:
        """返回 [(文档, 名次从1开始, 分数)]，已按分数降序、过滤 0 分。"""
        if self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)

        results: list[tuple[Document, int, float]] = []
        for doc_index, score in ranked[:k]:
            if score <= 0:  # 完全不匹配的块不要放进融合，否则等于给噪声投票
                break
            results.append((self._documents[doc_index], len(results) + 1, float(score)))
        return results


# ----------------------------------------------------------------------
# 索引缓存：以（collection, 块数, 最新摄取时间）为指纹
# ----------------------------------------------------------------------
_CACHE: dict[str, tuple[tuple[int, str], BM25Index]] = {}


def get_bm25_index(store: Any) -> BM25Index:
    """按需构建 / 复用 BM25 索引。

    依赖 store 的两个接口：`collection_name`、`index_signature()`、`all_documents()`。
    """
    collection = store.collection_name
    signature = store.index_signature()

    cached = _CACHE.get(collection)
    if cached is not None and cached[0] == signature:
        return cached[1]

    index = BM25Index(store.all_documents())
    _CACHE[collection] = (signature, index)
    return index


def clear_cache() -> None:
    """测试与运维用：强制下次重建索引。"""
    _CACHE.clear()
