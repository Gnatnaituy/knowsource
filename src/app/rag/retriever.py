"""检索编排器：把向量、BM25、rerank 组合成三种策略。

=== 三种模式 ===

    vector         问题 → 向量检索 top 20 → 取 top 5
    hybrid         问题 → 向量 top 20 ┐
                        BM25   top 20 ┴→ RRF 融合 → 取 top 5
    hybrid_rerank  同上 → cross-encoder 重排 → 取 top 5   （默认）

M2 的评估就是用数据回答"多花的这两步到底值不值"：
- hybrid 多花的是 BM25 索引和分词（几乎免费，毫秒级）；
- hybrid_rerank 多花的是**一次 API 调用和延迟**（约 200~300ms），
  所以必须证明它带来的质量提升配得上这个延迟。

=== 为什么把编排单独放一层？ ===

M1 的 `pipeline.retrieve` 只有一行向量检索。M2 之后它变成"多路召回 + 融合 + 重排"，
如果再塞进 pipeline，`answer()` 会越来越难读。单独一层的好处：
- CLI 的 `--explain`、评估脚本、API 都复用同一份编排逻辑，不会出现"线上和评估不一致"；
- 想试第 4 种策略（比如加 MMR 去重、加时间衰减），只改这里。

===

调试信息约定：每个阶段的分数会写进 `Document.metadata` 的 `_vector_score` /
`_bm25_rank` / `_rrf_score` / `_rerank_score` 等下划线前缀字段。
下划线前缀表示"内部调试字段"，不会返回给用户，也不会写进向量库。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.documents import Document

from app.config import Settings, get_settings
from app.errors import ProviderError
from app.rag.bm25 import get_bm25_index
from app.rag.fusion import rrf_fuse
from app.rag.store import KnowledgeStore
from app.rerank import get_reranker

logger = logging.getLogger(__name__)

RetrievalMode = str  # "vector" | "hybrid" | "hybrid_rerank"


@dataclass
class RetrievalTrace:
    """一次检索的完整过程，用于 --explain 和排错。

    这其实是"可观测性"的最小实现：不只给你最终结果，还给你每一步的中间结果。
    回答错的时候，你能一眼看出是"召回没召到"还是"重排排错了"。
    """

    mode: str
    final_hits: list[Document]
    vector_hits: list[Document] = field(default_factory=list)
    bm25_hits: list[Document] = field(default_factory=list)
    fused_hits: list[Document] = field(default_factory=list)
    reranked_hits: list[Document] = field(default_factory=list)
    rerank_used: bool = False
    warnings: list[str] = field(default_factory=list)


def retrieve_documents(
    question: str,
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    mode: RetrievalMode | None = None,
    top_k: int | None = None,
) -> RetrievalTrace:
    """执行检索，返回全过程记录（final_hits 就是最终给 LLM 的片段）。"""
    s = settings or get_settings()
    store = store or KnowledgeStore(s)
    mode = mode or s.rag_retrieval_mode
    top_k = top_k or s.rag_top_k

    # fetch_k 是"召回候选数"，通常远大于 top_k：给融合和重排留出选择空间
    fetch_k = max(s.rag_fetch_k, top_k)
    warnings: list[str] = []

    # ---------- ① 向量召回 ----------
    vector_hits: list[Document] = []
    for doc, score in store.similarity_search(question, k=fetch_k):
        doc.metadata.update({"_vector_score": round(score, 6)})
        vector_hits.append(doc)

    # ---------- ② BM25 召回（hybrid 模式才做） ----------
    bm25_hits: list[Document] = []
    fused_hits: list[Document] = list(vector_hits)

    if mode in ("hybrid", "hybrid_rerank"):
        try:
            index = get_bm25_index(store)
            for doc, rank, score in index.search(question, k=fetch_k):
                doc.metadata.update({"_bm25_rank": rank, "_bm25_score": round(score, 4)})
                bm25_hits.append(doc)
        except Exception as exc:  # noqa: BLE001 - 检索降级优于整体失败
            warnings.append(f"BM25 不可用，降级为纯向量检索: {type(exc).__name__}: {exc}")
            logger.warning("BM25 检索失败: %s", exc)

        if bm25_hits:
            fused = rrf_fuse(
                [vector_hits, bm25_hits],
                k=s.rag_rrf_k,
                weights=[s.rag_vector_weight, s.rag_bm25_weight],
            )
            fused_hits = []
            for doc, rrf_score in fused:
                doc.metadata.update({"_rrf_score": round(rrf_score, 8)})
                fused_hits.append(doc)

    # ---------- ③ 重排（hybrid_rerank 模式才做） ----------
    reranked_hits: list[Document] = list(fused_hits)
    rerank_used = False

    if mode == "hybrid_rerank":
        reranker = get_reranker(s)
        if reranker is None:
            warnings.append("rerank 未配置（缺 DASHSCOPE_API_KEY），降级为混合检索")
        elif fused_hits:
            candidates = fused_hits[:fetch_k]
            try:
                results = reranker.rerank(
                    question,
                    [doc.page_content for doc in candidates],
                    top_n=len(candidates),
                )
            except ProviderError as exc:
                # 重排是"锦上添花"，失败不该让整个问答 500
                warnings.append(f"rerank 调用失败，降级为混合检索: {exc}")
                logger.warning("rerank 失败: %s", exc)
            else:
                reranked_hits = []
                for hit in results:
                    doc = candidates[hit.index]
                    doc.metadata.update({"_rerank_score": round(hit.score, 6)})
                    reranked_hits.append(doc)
                rerank_used = True

    # ---------- ④ 截断 + 计算展示分数 ----------
    final_hits = reranked_hits[:top_k]
    if final_hits:
        max_rrf = max(
            (float(doc.metadata.get("_rrf_score", 0.0)) for doc in final_hits), default=0.0
        )
        for doc in final_hits:
            metadata = doc.metadata
            if "_rerank_score" in metadata:
                metadata["_final_score"] = metadata["_rerank_score"]
            elif mode == "vector":
                metadata["_final_score"] = metadata.get("_vector_score", 0.0)
            elif max_rrf > 0:
                # RRF 分数本身很小（0.01 量级），按本次最大值归一化，方便展示
                metadata["_final_score"] = float(metadata.get("_rrf_score", 0.0)) / max_rrf
            else:
                metadata["_final_score"] = metadata.get("_vector_score", 0.0)

    return RetrievalTrace(
        mode=mode,
        final_hits=final_hits,
        vector_hits=vector_hits,
        bm25_hits=bm25_hits,
        fused_hits=fused_hits,
        reranked_hits=reranked_hits,
        rerank_used=rerank_used,
        warnings=warnings,
    )
