"""LangGraph 工作流层（M4）。

    state.py       图状态定义（messages / route / retrieved / steps / citation_ok）
    routing.py     LLM 路由、相关性评分、query 改写（三个结构化输出节点的大脑）
    nodes.py       图节点：route / retrieve / grade / rewrite / inject_context / verify
    build.py       组装 StateGraph（条件边：检索-评分-改写循环）
    checkpoint.py  PostgresSaver 持久化（断点续跑的基础）
    service.py     对外服务：start / resume / stream / get_thread

设计对比（很重要）：
- M3 的 Agent 是"agentic RAG"：模型自己决定要不要查知识库（工具调用）。
- M4 的图是"controlled RAG"：**图**决定先检索、再评分、不合格就改写重查，
  agent 只负责"拿资料作答 + 查订单/建工单"。
两种模式没有绝对优劣：agentic 灵活但不可预测，controlled 可预测、可观测、可评估。
生产里常见做法是"图控制主流程，agent 处理局部工具编排"——正是本工程的做法。
"""

from app.graph.build import build_graph, get_workflow
from app.graph.service import ChatService, PendingAction, TurnResult

__all__ = ["build_graph", "get_workflow", "ChatService", "PendingAction", "TurnResult"]
