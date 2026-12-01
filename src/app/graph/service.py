"""工作流服务层：把 LangGraph 图包装成 API / CLI 好用的接口。

职责：
1. 管理 thread_id（会话标识）与 config；
2. 把 LangGraph 的原始返回（含 `__interrupt__`）翻译成业务语义的 TurnResult；
3. 提供三种调用方式：同步 start / 审批 resume / 流式 stream。

=== interrupt 的返回长什么样 ===

图在 HITL 处暂停时，invoke 返回的 state 里会有 `__interrupt__`：

    Interrupt(value={
        "action_requests": [{"name": "create_ticket", "args": {...}, "description": "..."}],
        "review_configs": [{"action_name": "create_ticket",
                            "allowed_decisions": ["approve", "edit", "reject", "respond"]}],
    })

服务层把它解析成 `PendingAction`（工具名/参数/可做的决策），
前端就能渲染出"是否批准创建工单？"的确认框。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.types import Command

from app.config import Settings, get_settings
from app.graph.state import last_ai_text
from app.messages import message_delta_text
from app.metrics import TokenUsage, UsageCollector, get_metrics

# 父图里的业务节点（用于流式进度事件；子图内部节点如 model/middleware 不暴露）
_PARENT_NODES = frozenset(
    {"route", "retrieve", "grade", "rewrite", "inject_context", "agent", "verify"}
)


@dataclass(frozen=True)
class PendingAction:
    """等待人工审批的动作。"""

    name: str
    arguments: dict[str, Any]
    description: str
    allowed_decisions: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TurnResult:
    """一轮对话的业务结果。"""

    thread_id: str
    status: str  # "completed" | "interrupted"
    answer: str
    pending_actions: list[PendingAction] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    citation_ok: bool | None = None
    latency_ms: int = 0
    message_count: int = 0
    route: str = ""
    total_tokens: int = 0

    @property
    def interrupted(self) -> bool:
        return self.status == "interrupted"


def _new_thread_id() -> str:
    return f"thread-{uuid.uuid4().hex[:12]}"


def _parse_interrupts(interrupts: Any) -> list[PendingAction]:
    """把 LangGraph 的 Interrupt 列表翻译成 PendingAction 列表。"""
    actions: list[PendingAction] = []
    for item in interrupts or []:
        value = getattr(item, "value", item)
        if not isinstance(value, dict):
            continue

        review: dict[str, list[str]] = {}
        for config in value.get("review_configs", []) or []:
            if isinstance(config, dict):
                review[str(config.get("action_name", ""))] = list(
                    config.get("allowed_decisions", []) or []
                )

        for request in value.get("action_requests", []) or []:
            if not isinstance(request, dict):
                continue
            name = str(request.get("name", ""))
            actions.append(
                PendingAction(
                    name=name,
                    arguments=dict(request.get("args") or {}),
                    description=str(request.get("description", "")),
                    allowed_decisions=review.get(name, []),
                )
            )
    return actions


class ChatService:
    """图工作流的对外服务。"""

    def __init__(self, graph: Any | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        # 显式注入的图（测试用 InMemorySaver）同时支持同步/异步；
        # 生产环境则分别懒加载 sync/async 两套图（checkpointer 类型不同）。
        self._sync_graph: Any | None = graph
        self._async_graph: Any | None = graph

    @property
    def graph(self) -> Any:
        if self._sync_graph is None:
            from app.graph.build import get_workflow

            self._sync_graph = get_workflow()
        return self._sync_graph

    # ------------------------------------------------------------------
    # 同步接口
    # ------------------------------------------------------------------
    def start(
        self,
        message: str,
        thread_id: str | None = None,
        *,
        user_id: str = "demo-user",
    ) -> TurnResult:
        thread_id = thread_id or _new_thread_id()
        collector = UsageCollector()
        started = time.perf_counter()
        result = self.graph.invoke(
            {"messages": [HumanMessage(content=message)], "user_id": user_id},
            self._config(thread_id, user_id, callbacks=[collector]),
        )
        turn = self._to_turn(result, thread_id, started, usage=collector.usage)
        self._record(turn, usage=collector.usage)
        return turn

    def resume(
        self,
        thread_id: str,
        *,
        decision: str = "approve",
        message: str | None = None,
    ) -> TurnResult:
        """处理审批：decision = approve / reject。

        `reject` 时会附带一条说明（模型会把它转述给用户）。
        """
        if decision == "approve":
            decisions = [{"type": "approve"}]
        else:
            decisions = [
                {
                    "type": "reject",
                    "message": message or "用户取消了该操作，请不要再次发起，并向用户说明。",
                }
            ]

        # 恢复执行时也要带上 user_id（save_memory 等工具从 config 里读它）
        state = self.graph.get_state(self._config(thread_id))
        user_id = str((state.values or {}).get("user_id") or "demo-user")

        collector = UsageCollector()
        started = time.perf_counter()
        result = self.graph.invoke(
            Command(resume={"decisions": decisions}),
            self._config(thread_id, user_id, callbacks=[collector]),
        )
        turn = self._to_turn(result, thread_id, started, usage=collector.usage)
        self._record(turn, usage=collector.usage)
        return turn

    def get_thread(self, thread_id: str) -> dict[str, Any]:
        """查看会话当前状态（持久化验证 / 前端恢复用）。"""
        state = self.graph.get_state(self._config(thread_id))
        values: dict[str, Any] = state.values or {}
        return {
            "thread_id": thread_id,
            "user_id": values.get("user_id") or "",
            "message_count": len(values.get("messages") or []),
            "next": list(state.next or []),
            "interrupted": bool(state.interrupts),
            "pending_actions": [action.__dict__ for action in _parse_interrupts(state.interrupts)],
            "route": values.get("route"),
            "steps": values.get("steps") or [],
            "citation_ok": values.get("citation_ok"),
            "summary": values.get("summary") or "",
            "memory_count": len(values.get("memories") or []),
        }

    # ------------------------------------------------------------------
    # 流式接口
    # ------------------------------------------------------------------
    def stream(
        self,
        message: str,
        thread_id: str | None = None,
        *,
        user_id: str = "demo-user",
    ) -> Iterator[dict[str, Any]]:
        """流式执行一轮对话，产出可序列化的事件（给 SSE 用）。

        事件类型：
            thread      本轮 thread_id
            node        某个图节点执行完成（进度提示）
            token       模型输出的片段（逐字）
            interrupted 需要人工审批（附带 pending_actions）
            done        正常完成（附带最终回答与引用校验）
            error       异常
        """
        thread_id = thread_id or _new_thread_id()
        yield {"event": "thread", "thread_id": thread_id}
        collector = UsageCollector()
        config = self._config(thread_id, user_id, callbacks=[collector])
        started = time.perf_counter()
        route = ""
        interrupted = False

        try:
            for mode, chunk in self.graph.stream(
                {"messages": [HumanMessage(content=message)], "user_id": user_id},
                config,
                stream_mode=["updates", "messages"],
            ):
                if mode == "updates":
                    for node_name, _update in (chunk or {}).items():
                        if node_name == "__interrupt__":
                            continue
                        yield {"event": "node", "node": node_name}
                elif mode == "messages":
                    message_chunk, metadata = chunk
                    text = _chunk_text(message_chunk)
                    if text:
                        node = (
                            metadata.get("langgraph_node") if isinstance(metadata, dict) else None
                        )
                        yield {"event": "token", "text": text, "node": node}
        except Exception as exc:  # noqa: BLE001 - 流式接口要把错误变成事件
            yield {"event": "error", "message": f"{type(exc).__name__}: {exc}"}
            return

        state = self.graph.get_state(config)
        values: dict[str, Any] = state.values or {}
        pending = _parse_interrupts(state.interrupts)
        route = str(values.get("route") or "")
        interrupted = bool(pending)

        if pending:
            yield {
                "event": "interrupted",
                "thread_id": thread_id,
                "pending_actions": [action.__dict__ for action in pending],
            }
        else:
            yield {
                "event": "done",
                "thread_id": thread_id,
                "answer": last_ai_text(values.get("messages") or []),
                "steps": values.get("steps") or [],
                "retrieved": values.get("retrieved") or [],
                "citation_ok": values.get("citation_ok"),
                "route": route,
                "total_tokens": collector.usage.total_tokens,
            }

        get_metrics().record(
            latency_ms=int((time.perf_counter() - started) * 1000),
            status="interrupted" if interrupted else "completed",
            route=route,
            usage=collector.usage,
        )

    async def astream(
        self,
        message: str,
        thread_id: str | None = None,
        *,
        user_id: str = "demo-user",
    ) -> AsyncIterator[dict[str, Any]]:
        """异步流式执行（真正的 token 级输出）。

        为什么异步版要用 `astream_events` 而不是 `astream(stream_mode="messages")`？
        因为 agent 是**子图**：父图的消息流模式不会把子图内部的 token 冒泡出来，
        而 `astream_events` 是事件流，能穿透子图拿到 `on_chat_model_stream`。

        token 只转发 `agent` 节点产生的：路由/评分/上下文注入这些中间模型调用的输出
        不是给用户看的。
        """
        thread_id = thread_id or _new_thread_id()
        yield {"event": "thread", "thread_id": thread_id}
        collector = UsageCollector()
        config = self._config(thread_id, user_id, callbacks=[collector])
        started = time.perf_counter()

        if self._async_graph is None:
            from app.graph.build import get_async_workflow

            self._async_graph = await get_async_workflow()
        graph = self._async_graph

        current_parent: str | None = None
        seen_nodes: set[str] = set()

        try:
            async for event in graph.astream_events(
                {"messages": [HumanMessage(content=message)], "user_id": user_id},
                config,
                version="v2",
            ):
                kind = event.get("event")
                metadata = event.get("metadata") or {}
                node = metadata.get("langgraph_node")

                if kind == "on_chain_start" and node in _PARENT_NODES and event.get("name") == node:
                    current_parent = node
                    if node not in seen_nodes:
                        seen_nodes.add(node)
                        yield {"event": "node", "node": node}
                elif (
                    kind == "on_chat_model_stream" and node == "model" and current_parent == "agent"
                ):
                    text = _chunk_text((event.get("data") or {}).get("chunk"))
                    if text:
                        yield {"event": "token", "text": text, "node": "agent"}
        except Exception as exc:  # noqa: BLE001
            yield {"event": "error", "message": f"{type(exc).__name__}: {exc}"}
            return

        state = await graph.aget_state(config)
        values: dict[str, Any] = state.values or {}
        pending = _parse_interrupts(state.interrupts)
        route = str(values.get("route") or "")

        if pending:
            yield {
                "event": "interrupted",
                "thread_id": thread_id,
                "pending_actions": [action.__dict__ for action in pending],
            }
        else:
            yield {
                "event": "done",
                "thread_id": thread_id,
                "answer": last_ai_text(values.get("messages") or []),
                "steps": values.get("steps") or [],
                "retrieved": values.get("retrieved") or [],
                "citation_ok": values.get("citation_ok"),
                "route": route,
                "total_tokens": collector.usage.total_tokens,
            }

        get_metrics().record(
            latency_ms=int((time.perf_counter() - started) * 1000),
            status="interrupted" if pending else "completed",
            route=route,
            usage=collector.usage,
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    @staticmethod
    def _record(turn: TurnResult, usage: TokenUsage | None = None) -> None:
        get_metrics().record(
            latency_ms=turn.latency_ms,
            status=turn.status,
            route=turn.route,
            usage=usage,
        )

    @staticmethod
    def _config(
        thread_id: str,
        user_id: str | None = None,
        *,
        callbacks: list[Any] | None = None,
    ) -> dict[str, Any]:
        configurable: dict[str, Any] = {"thread_id": thread_id}
        if user_id:
            configurable["user_id"] = user_id
        config: dict[str, Any] = {"configurable": configurable}
        if callbacks:
            config["callbacks"] = callbacks
        return config

    def _to_turn(
        self,
        result: dict[str, Any],
        thread_id: str,
        started: float,
        *,
        usage: TokenUsage | None = None,
    ) -> TurnResult:
        values = result if isinstance(result, dict) else {}
        messages: list[BaseMessage] = values.get("messages") or []
        pending = _parse_interrupts(values.get("__interrupt__"))

        return TurnResult(
            thread_id=thread_id,
            status="interrupted" if pending else "completed",
            answer="" if pending else last_ai_text(messages),
            pending_actions=pending,
            steps=values.get("steps") or [],
            retrieved=values.get("retrieved") or [],
            citation_ok=values.get("citation_ok"),
            latency_ms=int((time.perf_counter() - started) * 1000),
            message_count=len(messages),
            route=str(values.get("route") or ""),
            total_tokens=usage.total_tokens if usage else 0,
        )


def _chunk_text(chunk: Any) -> str:
    """从流式消息块里提取文本（可能为空，例如纯 tool_calls 块）。

    注意用 message_delta_text：分片文本必须保留换行/空格（见 app/messages.py）。
    """
    if not isinstance(chunk, BaseMessage):
        return ""
    if chunk.type not in ("ai", "AIMessageChunk"):
        return ""
    return message_delta_text(chunk)
