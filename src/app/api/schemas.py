"""API 边界模型（pydantic）。

内部用 dataclass（app/rag/models.py），边界用 pydantic：
边界模型负责**校验 + 序列化 + 生成 OpenAPI 文档**，和内部模型解耦，
以后内部字段调整不会直接破坏对外接口。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000, description="用户问题")
    top_k: int | None = Field(default=None, ge=1, le=20, description="检索片段数")


class Citation(BaseModel):
    index: int = Field(description="引用编号，从 1 开始")
    source: str = Field(description="文件相对路径")
    title: str
    page: int | None = Field(default=None, description="PDF 页码，Markdown 为 null")
    chunk_index: int = Field(description="同一文件内的块序号，从 0 开始")
    score: float | None = Field(default=None, description="向量相关度 0~1")
    text: str = Field(description="片段原文")


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    cited: list[int] = Field(description="答案中实际出现的引用编号")
    citation_valid: bool = Field(description="引用编号是否都落在 citations 范围内")
    latency_ms: int
    model: str


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class RetrieveResponse(BaseModel):
    question: str
    citations: list[Citation]


class IngestRequest(BaseModel):
    path: str = Field(
        description="相对仓库根目录的路径，且必须在 data/ 目录下",
        examples=["data/fixtures/sample_kb", "data/raw"],
    )
    force: bool = Field(default=False, description="忽略内容哈希，强制重建")


class IngestResponse(BaseModel):
    files_scanned: int
    files_added: int
    files_skipped: int
    chunks_added: int
    chunks_deleted: int
    errors: list[str]


class StatsResponse(BaseModel):
    collection: str
    chunks: int
    sources: int
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
