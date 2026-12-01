"""API 边界模型（pydantic）。

内部用 dataclass（app/rag/models.py），边界用 pydantic：
边界模型负责**校验 + 序列化 + 生成 OpenAPI 文档**，和内部模型解耦，
以后内部字段调整不会直接破坏对外接口。
"""

from __future__ import annotations

from typing import Any, Literal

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


# ======================================================================
# M4：图工作流
# ======================================================================
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="用户消息")
    thread_id: str | None = Field(
        default=None, description="会话 ID；不传则自动生成。同一个 thread_id 共享对话状态"
    )
    user_id: str = Field(default="demo-user", description="用户标识：长期记忆按它隔离，跨会话共享")


class PendingActionModel(BaseModel):
    name: str = Field(description="待审批的工具名")
    arguments: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    allowed_decisions: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "interrupted"]
    answer: str
    pending_actions: list[PendingActionModel] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list, description="图节点执行轨迹")
    retrieved: list[dict] = Field(default_factory=list, description="本轮检索到的片段")
    citation_ok: bool | None = None
    latency_ms: int = 0
    route: str = ""
    total_tokens: int = 0


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"] = Field(default="approve", description="审批决定")
    message: str | None = Field(default=None, description="拒绝时给用户的说明")


class MemoryItemModel(BaseModel):
    key: str
    text: str
    category: str
    created_at: str
    score: float | None = None


class ThreadStateResponse(BaseModel):
    thread_id: str
    user_id: str = ""
    message_count: int
    next: list[str] = Field(description="下次恢复时将要执行的节点")
    interrupted: bool
    pending_actions: list[dict] = Field(default_factory=list)
    route: str | None = None
    steps: list[str] = Field(default_factory=list)
    citation_ok: bool | None = None
    summary: str = ""
    memory_count: int = 0


class DocumentModel(BaseModel):
    source: str
    chunks: int


class TicketStatusUpdate(BaseModel):
    status: str = Field(
        min_length=1, max_length=50, description="工单新状态，如「处理中」「已关闭」"
    )


class TicketModel(BaseModel):
    ticket_id: str
    order_id: str
    issue: str
    priority: str
    status: str
    created_at: str
