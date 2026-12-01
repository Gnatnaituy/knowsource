"""Rerank：Qwen / gte-rerank-v2 重排序。

=== 为什么 RAG 一定要有 rerank？ ===

向量检索（bi-encoder）是"问题 → 向量，文档 → 向量，算余弦相似度"，
本质上是**把语义压缩进一个固定长度向量**，必然丢信息。
它的优点是快（可以预建索引、ANN 近似搜索），缺点是精度有限。

Cross-encoder 重排（reranker）则是把 (query, document) **成对**喂给模型打分，
不压缩、不看索引，精度高很多，但没法预计算，只能对少量候选（top 30~100）做。

所以工业界标准做法是两段式：
   召回（向量/BM25，快而糙，top 50） → 重排（cross-encoder，慢而准，top 5） → 给 LLM

=== 为什么单独写一个适配器？ ===

DashScope 的 rerank 没有 OpenAI 兼容接口，只能调原生 HTTP API：

    POST {base}/services/rerank/text-rerank/text-rerank
    Authorization: Bearer <key>
    {"model": "gte-rerank-v2",
     "input": {"query": "...", "documents": ["...", "..."]},
     "parameters": {"return_documents": false, "top_n": 5}}

返回 {"output": {"results": [{"index": 0, "relevance_score": 0.93}, ...]}}

这段代码顺便示范了"没有现成集成时，怎么给 LangChain 补一个组件"——
真实项目里你会反复做这件事。
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from app.config import Settings, get_settings
from app.errors import ConfigurationError, ProviderError

_RERANK_PATH = "/services/rerank/text-rerank/text-rerank"

# 不同 rerank 模型对单文档长度上限不同（general 版一般 4096 字符）。
# 超长文档直接截断：截断点之前的语义通常足够判断相关性，而且能避免请求 400。
_MAX_DOC_CHARS = 4000


@dataclass(frozen=True)
class RerankResult:
    """一条重排结果。index 指向传入 documents 列表的下标，不是文档 ID。"""

    index: int
    score: float


class QwenReranker:
    """调用 DashScope 原生 rerank 接口。用组合 httpx 是为了不引入额外 SDK。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = base_url.rstrip("/") + _RERANK_PATH
        self._timeout = timeout

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """对候选文档重新打分，按相关度降序返回。

        Args:
            query: 用户问题（或改写后的问题）。
            documents: 召回阶段的候选文档文本。
            top_n: 只返回前 N 条；None 表示全部返回。
        """
        if not documents:
            return []

        payload = {
            "model": self._model,
            "input": {
                "query": query[:2000],  # query 也有长度上限，防御性截断
                "documents": [d[:_MAX_DOC_CHARS] for d in documents],
            },
            "parameters": {
                "return_documents": False,  # 只要分数，不要原文（省带宽）
            },
        }
        if top_n is not None:
            payload["parameters"]["top_n"] = min(top_n, len(documents))

        try:
            resp = httpx.post(
                self._url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise ProviderError("dashscope-rerank", f"网络请求失败: {exc}") from exc

        if resp.status_code != 200:
            # 把服务端返回体带出来，否则排查 401/400 时只能靠猜
            raise ProviderError(
                "dashscope-rerank",
                f"HTTP {resp.status_code}: {resp.text[:300]}",
            )

        data = resp.json()
        results = (data.get("output") or {}).get("results") or []
        hits = [
            RerankResult(index=int(r["index"]), score=float(r["relevance_score"])) for r in results
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)


def get_reranker(settings: Settings | None = None) -> QwenReranker | None:
    """没配 Key 时返回 None，调用方应跳过重排而不是报错（优雅降级）。

    真实项目里"某一环不可用能否降级"必须显式设计：
    rerank 挂了 → 用召回顺序也能回答，只是质量下降，不该让整个问答 500。
    """
    s = settings or get_settings()
    if not s.rerank_configured():
        return None
    return QwenReranker(
        api_key=s.dashscope_api_key.get_secret_value(),
        model=s.qwen_rerank_model,
        base_url=s.dashscope_native_base_url,
    )


def ensure_reranker(settings: Settings | None = None) -> QwenReranker:
    """需要强制要求 rerank 的场景（比如评测脚本）用这个，缺配置直接报错。"""
    reranker = get_reranker(settings)
    if reranker is None:
        raise ConfigurationError(
            "rerank 需要 DASHSCOPE_API_KEY",
            hint="在 .env 里填 DASHSCOPE_API_KEY，或让调用方使用 get_reranker() 并接受降级",
        )
    return reranker
