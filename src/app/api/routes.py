"""FastAPI 路由层。

M0 只有健康检查和配置自检；从 M1 开始会加入 /ingest 和 /query，
M3 加入 /chat（带工具），M4 加入 /chat/stream（SSE 流式）。
路由层保持"薄"：只做参数校验和响应组装，业务逻辑放 app/rag、app/agent、app/graph。
"""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from app import __version__
from app.config import get_settings
from app.health import check_database
from app.observability import bootstrap_langsmith

router = APIRouter()


@router.get("/", tags=["meta"])
def root() -> dict:
    """人肉访问时的入口，告诉你当前进度和文档在哪。"""
    return {
        "name": "企业知识库 Agent 工作台",
        "version": __version__,
        "milestone": "M0 - 工程骨架",
        "docs": "/docs",
        "health": "/health",
        "next": "M1 文档摄取与最小可用 RAG",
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
