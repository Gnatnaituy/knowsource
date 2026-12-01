"""RRF（Reciprocal Rank Fusion）：把多个检索器的排名融合成一个排名。

=== 为什么用 RRF，而不是把分数加权相加？ ===

不同检索器的分数**不可比**：
- 向量检索的分数是 cosine 相似度（0~1 之间，且分布随模型变化）；
- BM25 的分数是无上界的词频统计值（可能是 0.5，也可能是 23.7）。

直接相加会被"分数尺度大"的那个检索器支配。所以工业界用 RRF：
**只看名次，不看分数**。

    RRF(d) = Σ_i  weight_i / (k + rank_i(d))

- rank 从 1 开始；
- k 是平滑常数（业界常用 60），作用是压低头部名次的绝对优势，
  避免"某个检索器排第一就永远赢"；
- 一个文档如果在两个检索器里都排前列，分数会叠加，自然胜出。

RRF 的优点：无需归一化、对异常分数鲁棒、实现简单，效果稳定。
这也是 Elasticsearch / Weaviate / Milvus 的混合检索默认使用的融合方式。
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document

DEFAULT_RRF_K = 60


def doc_key(doc: Document) -> str:
    """文档唯一标识。

    优先用 chunk_id（入库时生成的确定性 ID）；
    退化方案是 source#chunk_index——这保证"向量召回的第 2 名"和"BM25 召回的第 5 名"
    如果是同一个块，能被正确识别为同一个文档，而不是算成两条。
    """
    chunk_id = doc.metadata.get("chunk_id")
    if chunk_id:
        return str(chunk_id)
    return f"{doc.metadata.get('source', '')}#{doc.metadata.get('chunk_index', 0)}"


def rrf_fuse(
    ranked_lists: Sequence[Sequence[Document]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    top_n: int | None = None,
) -> list[tuple[Document, float]]:
    """融合多路排名，返回 [(文档, RRF 分数)]，按分数降序。

    Args:
        ranked_lists: 每个检索器的结果，按名次排列。
        k: RRF 平滑常数，默认 60。
        weights: 每路权重，例如给向量 1.0、BM25 0.5；默认等权。
        top_n: 只返回前 N 个。
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights 数量必须与 ranked_lists 一致")

    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}

    for weight, ranked in zip(weights, ranked_lists, strict=True):
        if weight <= 0:
            continue  # 权重为 0 = 关闭这一路，不要产生 0 分噪声
        for rank, doc in enumerate(ranked, start=1):
            key = doc_key(doc)
            documents.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if top_n is not None:
        ordered = ordered[:top_n]

    return [(documents[key], score) for key, score in ordered]
