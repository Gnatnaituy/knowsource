"""组装 LangGraph 工作流。

=== 图长什么样 ===

                        ┌──────────────(knowledge/action)──────────────┐
                        │                                              ▼
    START ──> route ────┤                                          retrieve ──> grade
                        │                                              │            │
                        │                                    (relevant)│            │(首次不相关)
                        │                                              ▼            ▼
                        │                                        inject_context   rewrite
                        │                                              │            │
                        └──(order/chat)────────────────────────────────┼────────────┘
                                                                       ▼
                                                                    agent ──> verify ──> END
                                                                      │
                                                         (create_ticket 调用)
                                                                      ▼
                                                              ⏸ interrupt（等审批）

=== 两个值得记住的设计 ===

1. **检索是图的一步，不是 agent 的工具**（controlled RAG）：
   好处是每次都会检索、每次都会评分、结果可复现可评估；
   代价是不够灵活（agent 无法自己决定"这次不查"）。
   本工程把"是否需要检索"交给 route 节点判断，折中了两者。

2. **危险动作放在子图的 HITL 中间件里**：
   agent 子图配置 `interrupt_on={"create_ticket": True}`，
   模型发起调用时图会暂停，审批通过才继续。
   interrupt 会沿着子图冒泡到父图，所以父图用同一个 checkpointer 就能续跑。
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.assistant import build_agent
from app.agent.business import BusinessBackend
from app.agent.tools import build_graph_tools
from app.config import Settings, get_settings
from app.graph import nodes
from app.graph.routing import (
    llm_grade,
    llm_rewrite,
    llm_route,
    llm_summarize,
)
from app.graph.state import RETRIEVAL_ROUTES, ChatState
from app.llm import get_chat_model
from app.memory.store import MemoryStore, get_memory_store
from app.rag.store import KnowledgeStore


def after_route(state: ChatState) -> str:
    """记忆加载之后：需要检索就走 retrieve，否则直接注入上下文（记忆/摘要）。"""
    return "retrieve" if state.get("route") in RETRIEVAL_ROUTES else "inject_context"


def after_grade(state: ChatState) -> str:
    """评分之后：不相关且还没改写过的，改写重查；否则注入上下文作答。

    最多改写一次（attempts < 1）——这是"成本可控"的取舍：
    无限改写会陷入循环，而通常第二次检索已经能显著改善。
    """
    if state.get("grade_ok"):
        return "inject_context"
    if int(state.get("attempts", 0)) < 1:
        return "rewrite"
    return "inject_context"


def build_graph(
    *,
    settings: Settings | None = None,
    checkpointer: Any = None,
    model: Any = None,
    router: Any = None,
    grader: Any = None,
    rewriter: Any = None,
    store: KnowledgeStore | None = None,
    backend: BusinessBackend | None = None,
    memory_store: MemoryStore | None = None,
    summarizer: Any = None,
) -> CompiledStateGraph:
    """构建并编译工作流。

    参数全部可注入，是为了让测试可以：
    - 用 InMemorySaver 代替 PostgresSaver（不连数据库）；
    - 用固定返回值的 router/grader/rewriter 代替 LLM 调用（不花钱、确定）；
    - 用脚本化模型代替真实模型（可断言工具调用）。
    """
    s = settings or get_settings()

    router_fn = router or (lambda messages: llm_route(messages, s))
    grader_fn = grader or (lambda question, documents: llm_grade(question, documents, s))
    rewriter_fn = rewriter or (lambda question: llm_rewrite(question, s))
    summarizer_fn = summarizer or (lambda previous, messages: llm_summarize(previous, messages, s))
    memory = memory_store or get_memory_store(s)

    # agent 子图：只保留订单/工单工具；create_ticket 需要人工审批。
    # streaming=True：让 SSE 能拿到逐 token 输出（非流式模型也能工作，只是粒度粗）。
    chat_model = model or get_chat_model(s, temperature=0, streaming=True)
    agent = build_agent(
        settings=s,
        model=chat_model,
        tools=build_graph_tools(settings=s, backend=backend, memory=memory),
        approve_tools={"create_ticket": True},
    )

    builder = StateGraph(ChatState)
    builder.add_node("route", partial(nodes.route_node, router=router_fn))
    builder.add_node("load_memory", partial(nodes.load_memory_node, memory=memory))
    builder.add_node(
        "compact",
        partial(
            nodes.compact_history_node,
            summarizer=summarizer_fn,
            compact_after=s.memory_compact_after,
            keep_recent=s.memory_keep_recent,
        ),
    )
    builder.add_node("retrieve", partial(nodes.retrieve_node, settings=s, store=store))
    builder.add_node("grade", partial(nodes.grade_node, grader=grader_fn))
    builder.add_node("rewrite", partial(nodes.rewrite_node, rewriter=rewriter_fn))
    builder.add_node("inject_context", nodes.inject_context_node)
    builder.add_node("agent", agent)
    builder.add_node("verify", nodes.verify_node)

    builder.add_edge(START, "route")
    builder.add_edge("route", "load_memory")
    builder.add_conditional_edges(
        "load_memory",
        after_route,
        {"retrieve": "retrieve", "inject_context": "inject_context"},
    )
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade", after_grade, {"inject_context": "inject_context", "rewrite": "rewrite"}
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("inject_context", "compact")
    builder.add_edge("compact", "agent")
    builder.add_edge("agent", "verify")
    builder.add_edge("verify", END)

    return builder.compile(checkpointer=checkpointer, name="kb_workflow")


_async_workflow: CompiledStateGraph | None = None


async def get_async_workflow() -> CompiledStateGraph:
    """异步版工作流（SSE 流式接口专用，使用 AsyncPostgresSaver）。

    与同步版共享同一套 checkpoint 表，因此 CLI 里聊到一半的会话，
    可以在 API 的流式接口里继续（只要 thread_id 相同）。
    """
    global _async_workflow
    if _async_workflow is not None:
        return _async_workflow

    from app.graph.checkpoint import get_async_checkpointer

    saver = await get_async_checkpointer()
    _async_workflow = build_graph(checkpointer=saver)
    return _async_workflow


@lru_cache(maxsize=1)
def get_workflow() -> CompiledStateGraph:
    """进程级单例（带 Postgres checkpointer）。

    FastAPI 每个请求都复用这张编译好的图；checkpointer 连接池也随之复用。
    """
    from app.graph.checkpoint import get_checkpointer

    return build_graph(checkpointer=get_checkpointer())
