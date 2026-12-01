"""Agent 编排层：`create_agent` + middleware = 一个可控的智能体循环。

=== Agent 循环到底是什么 ===

用户提问 → 模型决定"要不要调工具"：
  - 不调 → 直接回答，结束；
  - 调 → 执行工具 → 把结果作为 ToolMessage 塞回对话 → 模型再看一遍 → 决定下一步 …
这个循环会一直转到"模型不再调工具"或触发上限。

所以 Agent 的可靠性 = 工具描述质量 + 循环边界控制 + 失败处理。

=== 本文件用 middleware 解决的四个真实问题 ===

| middleware | 解决什么 |
|---|---|
| `PIIMiddleware` | 用户输入里的邮箱/卡号在进入模型前脱敏（合规） |
| `ToolCallLimitMiddleware` | 模型陷入"反复调工具"时强制止损（防死循环、防烧钱） |
| `ToolRetryMiddleware` | 工具偶发失败自动重试，而不是把错误直接丢给用户 |
| `ModelCallLimitMiddleware` | 模型调用次数上限（兜底） |
| `SummarizationMiddleware` | 对话过长时自动摘要早期内容（M5 会详细讲） |

没有这些边界的 Agent，在真实环境里就是一颗"会自己花钱的定时炸弹"：
一个 bug 可能让它整晚循环调用工具。

=== 为什么 build_agent 允许注入 model/tools？ ===

测试里要注入"脚本化的假模型"来离线验证循环，不花钱、结果确定。
生产代码默认走真实模型 —— 依赖注入不是为了炫技，是为了可测试。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.agent.prompts import AGENT_SYSTEM_PROMPT
from app.agent.tools import build_tools
from app.config import Settings, get_settings
from app.llm import get_chat_model
from app.messages import message_text

logger = logging.getLogger(__name__)

# 循环与成本的上限。数值不是越大越好：越大越"聪明"，但也越贵、越难调试。
MAX_TOOL_CALLS_PER_TURN = 8
MAX_MODEL_CALLS_PER_TURN = 10
SUMMARIZE_AFTER_MESSAGES = 24
KEEP_RECENT_MESSAGES = 8


@dataclass(frozen=True)
class ToolCallRecord:
    """一次工具调用的完整记录：用于 CLI 展示、测试断言、审计。"""

    name: str
    arguments: dict[str, Any]
    result: str
    status: str
    tool_call_id: str


@dataclass(frozen=True)
class AgentTurn:
    """一轮对话的结果。"""

    answer: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    new_messages: list[BaseMessage] = field(default_factory=list)
    latency_ms: int = 0

    @property
    def used_tools(self) -> bool:
        return bool(self.tool_calls)


def build_middleware(
    model: BaseChatModel,
    *,
    approve_tools: dict[str, bool] | None = None,
) -> list[Any]:
    """middleware 的顺序有讲究：先审批，再脱敏，然后限流/重试，最后摘要。

    Args:
        approve_tools: 需要人工审批的工具 -> 是否开启。
            M4 的图工作流传 {"create_ticket": True}：
            工具执行前会 interrupt，等 `Command(resume=...)` 批准后才真正执行。
    """
    middleware: list[Any] = []
    if approve_tools:
        middleware.append(HumanInTheLoopMiddleware(interrupt_on=approve_tools))
    middleware.extend(
        [
            # 合规：进入模型前把邮箱/卡号打码（trace 里也不会出现明文）
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
            # 成本与死循环：单轮工具调用上限
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS_PER_TURN, exit_behavior="continue"),
            # 可靠性：工具失败自动重试一次，仍失败则把错误信息交给模型处理
            ToolRetryMiddleware(max_retries=1, on_failure="continue"),
            # 兜底：模型调用次数上限（防止工具上限之后还有别的循环路径）
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS_PER_TURN, exit_behavior="end"),
            # 长对话压缩：超过阈值自动把早期消息摘要掉（M5 展开讲）
            SummarizationMiddleware(
                model=model,
                trigger=("messages", SUMMARIZE_AFTER_MESSAGES),
                keep=("messages", KEEP_RECENT_MESSAGES),
            ),
        ]
    )
    return middleware


def build_agent(
    *,
    settings: Settings | None = None,
    model: BaseChatModel | None = None,
    tools: list[BaseTool] | None = None,
    approve_tools: dict[str, bool] | None = None,
) -> Any:
    """构建 agent（返回编译后的 LangGraph 图）。

    注意：`create_agent` 返回的是 LangGraph 的 CompiledStateGraph ——
    LangChain 1.x 的 agent 本身就是一张图。M4 我们会直接用它内部的图能力
    （checkpointer / interrupt），所以现在先熟悉这个对象。
    """
    s = settings or get_settings()
    chat_model = model or get_chat_model(s, temperature=0)
    agent_tools = tools if tools is not None else build_tools(settings=s)

    return create_agent(
        chat_model,
        agent_tools,
        system_prompt=AGENT_SYSTEM_PROMPT,
        middleware=build_middleware(chat_model, approve_tools=approve_tools),
        name="kb_assistant",
    )


def run_turn(
    agent: Any,
    messages: list[BaseMessage],
    *,
    user_input: str | None = None,
    thread_id: str = "default",
) -> AgentTurn:
    """执行一轮对话。

    Args:
        messages: 之前的历史消息（调用方维护；M4 会换成 LangGraph checkpointer）。
        user_input: 本轮用户输入；为 None 时表示直接沿用 messages。
        thread_id: 预留（M4 的 checkpoint 用它区分会话）。

    Returns:
        AgentTurn：最终回答 + 本轮的所有工具调用 + 新增消息。
    """
    conversation = list(messages)
    if user_input is not None:
        conversation.append(HumanMessage(content=user_input))

    started = time.perf_counter()
    result = agent.invoke(
        {"messages": conversation},
        config={"configurable": {"thread_id": thread_id}},
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    all_messages: list[BaseMessage] = list(result["messages"])
    # agent 会把输入消息原样保留在开头，所以按长度切片就是"本轮新增"
    new_messages = all_messages[len(conversation) :]

    return AgentTurn(
        answer=_final_answer(new_messages),
        tool_calls=_extract_tool_calls(new_messages),
        new_messages=new_messages,
        latency_ms=latency_ms,
    )


def _extract_tool_calls(new_messages: list[BaseMessage]) -> list[ToolCallRecord]:
    """从新增消息里还原"模型调了什么工具、拿到了什么结果"。

    AIMessage.tool_calls 是模型"想调"的调用；
    真正执行结果在紧随其后的 ToolMessage 里，用 tool_call_id 对应。
    把两者配起来，才能诊断"是选错工具，还是工具返回了错数据"。
    """
    tool_results: dict[str, ToolMessage] = {
        message.tool_call_id: message
        for message in new_messages
        if isinstance(message, ToolMessage)
    }

    records: list[ToolCallRecord] = []
    for message in new_messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            call_id = str(call.get("id") or "")
            tool_message = tool_results.get(call_id)
            records.append(
                ToolCallRecord(
                    name=str(call.get("name", "")),
                    arguments=dict(call.get("args") or {}),
                    result=message_text(tool_message) if tool_message else "",
                    status=str(
                        getattr(tool_message, "status", "success") if tool_message else "missing"
                    ),
                    tool_call_id=call_id,
                )
            )
    return records


def _final_answer(new_messages: list[BaseMessage]) -> str:
    """最后一个"有文本的 AI 消息"就是最终回答。

    为什么不用 messages[-1]？因为触发调用上限时，最后一条可能是
    "只带 tool_calls、没有文本"的 AIMessage，直接取会得到空回答。
    """
    for message in reversed(new_messages):
        if isinstance(message, AIMessage):
            text = message_text(message)
            if text:
                return text
    return "（本轮没有生成文本回答：可能触发了工具/模型调用上限，请简化问题后重试）"


def chat_once(
    user_input: str,
    *,
    settings: Settings | None = None,
    agent: Any | None = None,
) -> AgentTurn:
    """单轮快捷入口（一次性问答，无历史）。"""
    active_agent = agent or build_agent(settings=settings)
    return run_turn(active_agent, [], user_input=user_input)


def describe_tools(tools: list[BaseTool]) -> list[dict[str, str]]:
    """给 CLI 的 /tools 命令看的工具清单。"""
    described: list[dict[str, str]] = []
    for tool_item in tools:
        schema = getattr(tool_item, "args_schema", None)
        params = ", ".join(schema.model_fields) if schema is not None else ""
        described.append(
            {
                "name": tool_item.name,
                "description": (tool_item.description or "").strip().split("\n")[0],
                "params": params,
            }
        )
    return described
