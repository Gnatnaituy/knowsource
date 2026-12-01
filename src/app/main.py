"""FastAPI 应用入口：`make api` 启动，访问 http://127.0.0.1:8000/docs

分层约定（M0 就定好，后面才不乱）：
    main.py      组装应用（中间件、路由、生命周期）
    api/routes.py HTTP 协议细节（状态码、响应结构）
    rag/ agent/ graph/  业务逻辑（与 HTTP 无关，可被脚本/测试直接调用）
"""

from __future__ import annotations

from fastapi import FastAPI

from app import __version__
from app.api import router
from app.bootstrap import init_runtime

app = FastAPI(
    title="企业知识库 Agent 工作台",
    version=__version__,
    description=(
        "一个用来学习 RAG / Agent / LangChain / LangGraph / "
        "LangSmith / Function Calling 的真实工程。M0：工程骨架与可观测性。"
    ),
)

# 启动期初始化（日志 + LangSmith 环境变量）。放在模块级而不是 lifespan 里，
# 是为了让 `uvicorn --reload` 的子进程在 import 时也完成初始化。
init_runtime()

app.include_router(router)
