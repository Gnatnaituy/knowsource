"""FastAPI 路由层。

M0：健康检查 + 配置自检
M1：/v1/query（问答）、/v1/retrieve（只检索，调试用）、/v1/ingest（API 摄取）、/v1/stats

路由层保持"薄"：参数校验 → 调 pipeline → 组装响应。
业务逻辑都在 app/rag/ 里，所以 CLI 和 HTTP 共用同一套实现。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response, status

from app import ROOT_DIR, __version__
from app.api.schemas import (
    Citation,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    StatsResponse,
)
from app.config import get_settings
from app.errors import ConfigurationError
from app.health import check_database
from app.observability import bootstrap_langsmith
from app.rag.pipeline import answer, ingest_path, retrieve
from app.rag.store import KnowledgeStore, StoreError

router = APIRouter()

DATA_DIR = (ROOT_DIR / "data").resolve()


@lru_cache(maxsize=1)
def get_store() -> KnowledgeStore:
    """进程级单例。

    为什么不能每次请求 new 一个 KnowledgeStore？
    因为里面持有 SQLAlchemy Engine（连接池）。每个请求建一个 engine 会迅速打满数据库连接，
    这是很典型的性能事故。engine 的生命周期应该是"进程"，不是"请求"。
    """
    return KnowledgeStore(get_settings())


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
        "name": "企业知识库 Agent 工作台",
        "version": __version__,
        "milestone": "M1 - 文档摄取与最小可用 RAG",
        "docs": "/docs",
        "health": "/health",
        "next": "M2 RAG 调优与评估（混合检索 / rerank / 评估集）",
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


@router.post("/v1/ingest", response_model=IngestResponse, tags=["rag"])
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
