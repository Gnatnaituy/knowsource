"""RAG 层的数据结构。

为什么用 dataclass 而不是 pydantic？
- 内部传递用 dataclass：轻、快、类型清晰，不需要序列化能力；
- 只有 API 边界（app/api/schemas.py）才用 pydantic 做校验和序列化。
这是"内部模型"和"边界模型"分离的常见做法：边界改字段不会影响内部逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievedChunk:
    """检索命中的一个片段，也是最终返回给用户的引用单位。"""

    text: str
    source: str  # 相对仓库根目录的路径，例如 data/fixtures/sample_kb/退款政策.md
    title: str
    page: int | None  # PDF 页码（从 1 开始）；Markdown/TXT 为 None
    chunk_index: int
    score: float | None = None  # 相关度（0~1，越大越相关）；BM25/rerank 阶段会再赋值


@dataclass(frozen=True)
class IngestReport:
    """一次摄取的结果。字段刻意做成可以直接展示给人看的样子。"""

    files_scanned: int = 0
    files_added: int = 0
    files_skipped: int = 0
    chunks_added: int = 0
    chunks_deleted: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class AnswerResult:
    """一次问答的完整结果：答案 + 引用 + 元信息。"""

    question: str
    answer: str
    contexts: list[RetrievedChunk]
    cited: list[int]  # 答案里实际引用了哪几个编号（1-based）
    latency_ms: int
    model: str

    @property
    def citation_valid(self) -> bool:
        """答案引用的编号是否都在 contexts 范围内（防模型编造引用）。"""
        return all(1 <= i <= len(self.contexts) for i in self.cited)
