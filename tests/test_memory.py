"""M5 测试：长期记忆 + 短期压缩（全部离线）。

- 记忆存储：remember / recall / list / forget / clear（InMemoryStore）
- save_memory 工具：从 RunnableConfig 读 user_id，写入对应 namespace
- 图注入：召回的记忆出现在模型看到的上下文里
- 短期压缩：超过阈值后旧消息被摘要替换、摘要进入后续上下文
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from app.agent.tools import build_tools
from app.config import Settings
from app.graph.routing import GradeDecision, RouteDecision
from app.memory.store import build_memory_store
from app.rag import bm25
from tests.fakes import ScriptedToolCallingModel, StubStore


def _memory(settings: Settings):
    return build_memory_store(settings)


# ======================================================================
# 记忆存储
# ======================================================================
def test_memory_remember_recall_forget(offline_settings: Settings) -> None:
    memory = _memory(offline_settings)

    first = memory.remember("u1", "用户偏好简短回答，不要表格", category="preference")
    memory.remember("u1", "用户常用收货城市是上海", category="profile")
    memory.remember("u2", "另一个用户的偏好")

    items = memory.list_all("u1")
    assert len(items) == 2
    assert {item.text for item in items} == {
        "用户偏好简短回答，不要表格",
        "用户常用收货城市是上海",
    }

    # 语义检索（离线用确定性假向量，至少能返回结果、不能断言顺序）
    recalled = memory.recall("u1", query="回答风格")
    assert recalled
    assert all(item.key for item in recalled)

    memory.forget("u1", first.key)
    assert len(memory.list_all("u1")) == 1
    assert len(memory.list_all("u2")) == 1  # 用户之间隔离

    assert memory.clear("u1") == 1
    assert memory.list_all("u1") == []


def test_memory_namespace_isolated_per_user(offline_settings: Settings) -> None:
    memory = _memory(offline_settings)
    memory.remember("alice", "alice 的偏好")
    memory.remember("bob", "bob 的偏好")

    assert [item.text for item in memory.list_all("alice")] == ["alice 的偏好"]
    assert [item.text for item in memory.list_all("bob")] == ["bob 的偏好"]


# ======================================================================
# save_memory 工具
# ======================================================================
def test_save_memory_tool_uses_user_id_from_config(offline_settings: Settings) -> None:
    memory = _memory(offline_settings)
    tools = build_tools(
        settings=offline_settings,
        store=StubStore([]),
        memory=memory,
        include_search=False,
    )
    tool = next(item for item in tools if item.name == "save_memory")

    result = tool.invoke(
        {"text": "用户偏好简短回答", "category": "preference"},
        config={"configurable": {"user_id": "u1"}},
    )

    assert "已写入长期记忆" in result
    items = memory.list_all("u1")
    assert len(items) == 1
    assert items[0].text == "用户偏好简短回答"
    assert items[0].category == "preference"


def test_save_memory_tool_requires_user_id(offline_settings: Settings) -> None:
    memory = _memory(offline_settings)
    tools = build_tools(
        settings=offline_settings, store=StubStore([]), memory=memory, include_search=False
    )
    tool = next(item for item in tools if item.name == "save_memory")

    result = tool.invoke({"text": "用户偏好简短回答"})

    assert "缺少用户标识" in result
    assert memory.list_all("u1") == []


# ======================================================================
# 图集成：召回注入 + 短期压缩
# ======================================================================
def _build_pair(settings: Settings, responses, *, route="order", memory=None, summarizer=None):
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent.business import BusinessBackend, Order, OrderItem
    from app.graph.build import build_graph
    from app.graph.service import ChatService

    bm25.clear_cache()
    model = ScriptedToolCallingModel(responses=responses)
    order = Order(
        "A123",
        "已发货",
        "顺丰",
        "SF1",
        [OrderItem("音箱", 1)],
        499.0,
        "2026-11-28",
        "2026-12-02",
        "已到上海",
    )
    graph = build_graph(
        settings=settings,
        checkpointer=InMemorySaver(),
        model=model,
        store=StubStore([]),
        backend=BusinessBackend(orders={"A123": order}),
        memory_store=memory,
        summarizer=summarizer,
        router=lambda messages: RouteDecision(route=route),
        grader=lambda question, documents: GradeDecision(relevant=True),
        rewriter=lambda question: question,
    )
    return ChatService(graph=graph, settings=settings), model


def test_memory_injected_into_agent_context(offline_settings: Settings) -> None:
    memory = _memory(offline_settings)
    memory.remember("u1", "用户偏好简短回答，不要表格")
    service, model = _build_pair(offline_settings, [AIMessage(content="好的。")], memory=memory)

    result = service.start("我的订单到哪了", thread_id="mem-1", user_id="u1")

    assert any(step.startswith("memory:load:") for step in result.steps)
    seen = "\n".join(str(message.content) for message in model.seen_messages[0])
    assert "用户偏好简短回答，不要表格" in seen


def test_short_term_compaction_summarizes_old_messages(offline_settings: Settings) -> None:
    settings = offline_settings.model_copy(
        update={"memory_compact_after": 4, "memory_keep_recent": 2}
    )
    memory = _memory(settings)
    calls: list[int] = []

    def summarizer(previous: str, messages) -> str:
        calls.append(len(messages))
        return f"摘要（{len(messages)} 条）"

    service, _model = _build_pair(
        settings,
        [AIMessage(content="回答1"), AIMessage(content="回答2"), AIMessage(content="回答3")],
        memory=memory,
        summarizer=summarizer,
    )

    service.start("第一轮", thread_id="mem-compact", user_id="u1")
    service.start("第二轮", thread_id="mem-compact", user_id="u1")
    result = service.start("第三轮", thread_id="mem-compact", user_id="u1")

    assert calls, "超过阈值后应该调用摘要器"
    assert any(step.startswith("compact:") for step in result.steps)
    thread = service.get_thread("mem-compact")
    assert thread["summary"].startswith("摘要")
    assert thread["message_count"] < 8  # 旧消息被删除，状态没有无限增长
