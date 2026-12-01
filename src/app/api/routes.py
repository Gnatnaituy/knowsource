"""FastAPI 路由层。

M0：健康检查 + 配置自检
M1：/v1/query（问答）、/v1/retrieve（只检索，调试用）、/v1/ingest（API 摄取）、/v1/stats

路由层保持"薄"：参数校验 → 调 pipeline → 组装响应。
业务逻辑都在 app/rag/ 里，所以 CLI 和 HTTP 共用同一套实现。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from fastapi.responses import StreamingResponse

from app import ROOT_DIR, __version__
from app.agent.business import get_backend
from app.api.schemas import (
    ApprovalRequest,
    ChatRequest,
    ChatResponse,
    Citation,
    DocumentModel,
    IngestRequest,
    IngestResponse,
    MemoryItemModel,
    PendingActionModel,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    StatsResponse,
    ThreadStateResponse,
    TicketModel,
    TicketStatusUpdate,
)
from app.config import get_settings
from app.errors import ConfigurationError
from app.graph.service import ChatService, TurnResult
from app.health import check_database
from app.memory.store import get_memory_store
from app.metrics import get_metrics
from app.observability import bootstrap_langsmith
from app.rag import bm25
from app.rag.pipeline import answer, ingest_path, retrieve
from app.rag.store import StoreError, get_store

router = APIRouter()


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """轻量鉴权：配置了 API_ACCESS_KEY 时，写接口要求携带匹配的请求头。

    学习工程的边界：真实生产应该用 OAuth2/JWT + 用户上下文，
    但"用密钥保护写接口"是理解鉴权最小示例。
    """
    expected = get_settings().api_access_key.get_secret_value().strip()
    if expected and x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少或错误的 X-API-Key",
        )


DATA_DIR = (ROOT_DIR / "data").resolve()


def _to_citations(result) -> list[Citation]:
    return [
        Citation(
            index=index,
            source=chunk.source,
            title=chunk.title,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            score=chunk.score,
            text=chunk.text,
        )
        for index, chunk in enumerate(result, start=1)
    ]


# ----------------------------------------------------------------------
# M0：元信息 / 健康检查
# ----------------------------------------------------------------------
@router.get("/", tags=["meta"])
def root() -> dict:
    """人肉访问时的入口，告诉你当前进度和文档在哪。"""
    return {
        "name": "知源 · KnowSource",
        "version": __version__,
        "milestone": "M6 - 产品化收官（前端 / 指标 / 门禁 / CI）",
        "docs": "/docs",
        "health": "/health",
        "next": "按需扩展：多智能体 / 更大评估集 / OpenTelemetry 接入",
    }


@router.get("/health", tags=["meta"])
def health() -> dict:
    """存活探针 + 配置自检（不依赖外部服务，永远快速返回）。"""
    s = get_settings()
    ls = bootstrap_langsmith(s)  # 幂等，确保子进程/热重载后环境变量仍在
    return {
        "status": "ok",
        "version": __version__,
        "checks": {
            "llm": {"configured": s.llm_configured(), "provider": s.llm_provider},
            "embedding": {"configured": s.embedding_configured(), "provider": s.embedding_provider},
            "rerank": {"configured": s.rerank_configured(), "model": s.qwen_rerank_model},
            "langsmith": {"enabled": ls.enabled, "project": ls.project, "reason": ls.reason},
        },
        "config": s.snapshot(),
    }


@router.get("/health/ready", tags=["meta"])
def ready(response: Response) -> dict:
    """就绪探针：依赖不通返回 503，让编排系统不要给这个实例发流量。"""
    s = get_settings()
    db = check_database(s.database_url)
    if not db.ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "ready" if db.ok else "not_ready",
        "database": {
            "ok": db.ok,
            "detail": db.detail,
            "pgvector": db.pgvector_version,
        },
    }


# ----------------------------------------------------------------------
# M1：RAG
# ----------------------------------------------------------------------
@router.post("/v1/query", response_model=QueryResponse, tags=["rag"])
def query(request: QueryRequest) -> QueryResponse:
    """检索 + 生成，返回答案和可核对的引用。"""
    try:
        result = answer(request.question, top_k=request.top_k, store=get_store())
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        citations=_to_citations(result.contexts),
        cited=result.cited,
        citation_valid=result.citation_valid,
        latency_ms=result.latency_ms,
        model=result.model,
    )


@router.post("/v1/retrieve", response_model=RetrieveResponse, tags=["rag"])
def retrieve_only(request: RetrieveRequest) -> RetrieveResponse:
    """只检索不生成：调检索参数、排查"为什么答错"时最有用。"""
    try:
        contexts = retrieve(request.question, top_k=request.top_k, store=get_store())
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return RetrieveResponse(question=request.question, citations=_to_citations(contexts))


@router.post(
    "/v1/ingest",
    response_model=IngestResponse,
    tags=["rag"],
    dependencies=[Depends(require_api_key)],
)
def ingest(request: IngestRequest) -> IngestResponse:
    """通过 API 摄取文档。限制在 data/ 目录内，防止路径穿越读到系统文件。"""
    target = _resolve_ingest_path(request.path)
    try:
        report = ingest_path(target, store=get_store(), force=request.force)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return IngestResponse(
        files_scanned=report.files_scanned,
        files_added=report.files_added,
        files_skipped=report.files_skipped,
        chunks_added=report.chunks_added,
        chunks_deleted=report.chunks_deleted,
        errors=report.errors,
    )


@router.get("/v1/stats", response_model=StatsResponse, tags=["rag"])
def stats() -> StatsResponse:
    try:
        return StatsResponse(**get_store().stats())
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ----------------------------------------------------------------------
# M4：LangGraph 工作流（带人工审批与断点续跑）
# ----------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """进程级单例：复用编译好的图与 Postgres checkpointer。"""
    return ChatService()


def _to_chat_response(result: TurnResult) -> ChatResponse:
    return ChatResponse(
        thread_id=result.thread_id,
        status=result.status,  # type: ignore[arg-type]
        answer=result.answer,
        pending_actions=[
            PendingActionModel(
                name=action.name,
                arguments=action.arguments,
                description=action.description,
                allowed_decisions=action.allowed_decisions,
            )
            for action in result.pending_actions
        ],
        steps=result.steps,
        retrieved=result.retrieved,
        citation_ok=result.citation_ok,
        latency_ms=result.latency_ms,
        route=result.route,
        total_tokens=result.total_tokens,
    )


@router.get("/v1/metrics", tags=["meta"])
def metrics_snapshot() -> dict:
    """进程内指标：请求量、延迟分位数、token 用量、路由分布（M6 成本/性能观测）。"""
    return get_metrics().snapshot()


@router.get("/v1/documents", response_model=list[DocumentModel], tags=["admin"])
def list_documents() -> list[DocumentModel]:
    """知识库里每个来源文件的块数（管理台「知识库」页）。"""
    return [DocumentModel(**item) for item in get_store().list_sources()]


@router.delete("/v1/documents", tags=["admin"], dependencies=[Depends(require_api_key)])
def delete_document(source: str) -> dict:
    """按来源删除文档（管理台用；BM25 缓存需要同步失效）。"""
    deleted = get_store().delete_by_source(source)
    if deleted:
        bm25.clear_cache()
    return {"source": source, "deleted": deleted}


@router.post(
    "/v1/chat", response_model=ChatResponse, tags=["agent"], dependencies=[Depends(require_api_key)]
)
def chat(request: ChatRequest) -> ChatResponse:
    """执行一轮对话（可能返回 interrupted，表示等待人工审批）。"""
    try:
        result = get_chat_service().start(
            request.message, request.thread_id, user_id=request.user_id
        )
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _to_chat_response(result)


@router.post("/v1/chat/stream", tags=["agent"], dependencies=[Depends(require_api_key)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """SSE 流式对话：node=图节点进度，token=逐字输出，最后 done/interrupted。

    用异步实现是因为真正的 token 级流式需要 `astream_events`（穿透 agent 子图），
    而异步 API 要求 AsyncPostgresSaver（见 app/graph/checkpoint.py）。
    """

    async def events() -> AsyncIterator[str]:
        try:
            async for event in get_chat_service().astream(request.message, request.thread_id):
                payload = json.dumps(event, ensure_ascii=False)
                yield f"event: {event['event']}\ndata: {payload}\n\n"
        except Exception as exc:  # noqa: BLE001 - 流式接口用事件报错
            payload = json.dumps({"event": "error", "message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/v1/approvals/{thread_id}", response_model=ChatResponse, tags=["agent"])
def approve(thread_id: str, request: ApprovalRequest) -> ChatResponse:
    """审批：approve 继续执行被拦截的工具；reject 取消并让模型向用户解释。"""
    try:
        result = get_chat_service().resume(
            thread_id, decision=request.decision, message=request.message
        )
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _to_chat_response(result)


@router.get("/v1/threads/{thread_id}", response_model=ThreadStateResponse, tags=["agent"])
def thread_state(thread_id: str) -> ThreadStateResponse:
    """查看会话状态：验证"进程重启后状态还在"最直接的接口。"""
    try:
        data = get_chat_service().get_thread(thread_id)
    except StoreError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ThreadStateResponse(**data)


@router.get("/v1/memories/{user_id}", response_model=list[MemoryItemModel], tags=["memory"])
def list_memories(user_id: str) -> list[MemoryItemModel]:
    """查看某个用户的长期记忆（用于演示与纠错）。"""
    items = get_memory_store().list_all(user_id)
    return [
        MemoryItemModel(
            key=item.key,
            text=item.text,
            category=item.category,
            created_at=item.created_at,
            score=item.score,
        )
        for item in items
    ]


@router.delete(
    "/v1/memories/{user_id}/{key}", tags=["memory"], dependencies=[Depends(require_api_key)]
)
def forget_memory(user_id: str, key: str) -> dict:
    """删除一条长期记忆（用户说"忘掉"时用）。"""
    get_memory_store().forget(user_id, key)
    return {"deleted": key, "user_id": user_id}


@router.delete("/v1/memories/{user_id}", tags=["memory"], dependencies=[Depends(require_api_key)])
def clear_memories(user_id: str) -> dict:
    """清空某个用户的全部长期记忆（管理台/隐私合规用）。"""
    removed = get_memory_store().clear(user_id)
    return {"user_id": user_id, "deleted": removed}


@router.post("/v1/admin/eval-gate", tags=["admin"], dependencies=[Depends(require_api_key)])
def run_eval_gate(top_k: int = 5) -> dict:
    """在管理台手动跑离线检索门禁（BM25，不花 token）。"""
    from app.scripts.eval_gate import run_gate

    return run_gate(top_k=top_k)


@router.get("/v1/tickets", response_model=list[TicketModel], tags=["agent"])
def list_tickets() -> list[TicketModel]:
    """模拟业务后台里已创建的工单（用于演示审批确实产生/不产生副作用）。"""
    return [TicketModel(**ticket) for ticket in get_backend().list_tickets()]


@router.patch(
    "/v1/tickets/{ticket_id}",
    response_model=TicketModel,
    tags=["admin"],
    dependencies=[Depends(require_api_key)],
)
def update_ticket(ticket_id: str, request: TicketStatusUpdate) -> TicketModel:
    """管理台用：更新工单状态（演示后台是内存 mock，重启即失效）。"""
    updated = get_backend().update_ticket_status(ticket_id, request.status)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"工单不存在: {ticket_id}"
        )
    return TicketModel(**updated)


def _resolve_ingest_path(raw_path: str) -> Path:
    """只允许读取 data/ 目录。安全无小事：没有这个检查，/v1/ingest 就是一个读文件漏洞。"""
    candidate = Path(raw_path)
    candidate = (candidate if candidate.is_absolute() else ROOT_DIR / candidate).resolve()
    if candidate != DATA_DIR and DATA_DIR not in candidate.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="path 必须是 data/ 目录下的文件或目录",
        )
    return candidate
