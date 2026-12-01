"""M3 测试：工具契约 + Agent 循环（全部离线、零成本）。

覆盖三类最容易出问题的地方：
1. 工具 schema 是否可被模型正确理解（description 不能空）；
2. 业务错误是否转成可读文本（而不是把异常抛给 agent）；
3. Agent 循环是否正确：调工具 → 拿到 ToolMessage → 生成最终回答；PII 是否脱敏。
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from app.agent.assistant import build_agent, describe_tools, run_turn
from app.agent.business import BusinessBackend, Order, OrderItem
from app.agent.tools import build_tools
from app.config import Settings
from app.rag import bm25
from tests.fakes import ScriptedToolCallingModel, StubStore


def _backend(order_id: str = "A123") -> BusinessBackend:
    order = Order(
        order_id=order_id,
        status="已发货",
        carrier="顺丰速运",
        tracking_no="SF1234567890",
        items=[OrderItem(name="星海智能音箱 S1", qty=1)],
        amount=499.0,
        created_at="2026-11-28 14:02",
        estimated_delivery="2026-12-02",
        latest_event="2026-12-01 09:12 快件已到达【上海转运中心】",
    )
    return BusinessBackend(orders={order_id: order})


def _tools(settings: Settings, backend: BusinessBackend | None = None) -> list[BaseTool]:
    return build_tools(
        settings=settings,
        store=StubStore([]),
        backend=backend or _backend(),
    )


def _get(tools: list[BaseTool], name: str) -> BaseTool:
    return next(item for item in tools if item.name == name)


# ======================================================================
# 工具契约
# ======================================================================
def test_tools_registered_with_arg_descriptions(offline_settings: Settings) -> None:
    tools = _tools(offline_settings)

    assert [item.name for item in tools] == [
        "search_knowledge_base",
        "get_order_status",
        "create_ticket",
    ]

    # 参数描述不能为空：模型就是靠这些描述填参数的
    order_arg = _get(tools, "get_order_status").args_schema.model_fields["order_id"]
    assert order_arg.description
    assert order_arg.metadata  # pattern 等约束会被序列化进 schema

    for info in describe_tools(tools):
        assert info["description"], f"{info['name']} 缺少工具描述"


def test_search_tool_returns_numbered_sources(offline_settings: Settings) -> None:
    bm25.clear_cache()  # 避免上一个测试污染内存索引
    document = Document(
        page_content="退款将在仓库验收合格后 3 个工作日内发起。",
        metadata={"source": "客服-退款与售后政策.md", "chunk_index": 0},
    )
    tools = build_tools(
        settings=offline_settings,
        store=StubStore([document]),
        backend=_backend(),
    )

    result = _get(tools, "search_knowledge_base").invoke({"query": "退款多久到账"})

    assert "[1]" in result  # 模型要能引用
    assert "客服-退款与售后政策.md" in result


def test_order_tool_success_and_not_found(offline_settings: Settings) -> None:
    tool = _get(_tools(offline_settings), "get_order_status")

    found = tool.invoke({"order_id": "A123"})
    assert "已发货" in found
    assert "SF1234567890" in found

    missing = tool.invoke({"order_id": "Z999"})
    # 业务错误不抛异常，而是返回可读文本让模型继续对话
    assert "未找到订单" in missing


def test_create_ticket_tool(offline_settings: Settings) -> None:
    backend = _backend()
    tool = _get(_tools(offline_settings, backend), "create_ticket")

    result = tool.invoke(
        {"order_id": "A123", "issue": "音箱外壳有划痕，申请换货", "priority": "high"}
    )

    assert "工单号" in result
    assert len(backend.tickets) == 1
    assert backend.tickets[0].priority == "high"


def test_create_ticket_validates_priority(offline_settings: Settings) -> None:
    tool = _get(_tools(offline_settings), "create_ticket")

    with pytest.raises(ValidationError):
        tool.invoke({"order_id": "A123", "issue": "商品有问题", "priority": "urgent"})


# ======================================================================
# Agent 循环
# ======================================================================
def _tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def test_agent_calls_tool_then_answers(offline_settings: Settings) -> None:
    model = ScriptedToolCallingModel(
        responses=[
            _tool_call("get_order_status", {"order_id": "A123"}),
            AIMessage(content="订单 A123 已发货，顺丰运单号 SF1234567890，预计 12 月 2 日送达。"),
        ]
    )
    tools = _tools(offline_settings)
    agent = build_agent(settings=offline_settings, model=model, tools=tools)

    turn = run_turn(agent, [], user_input="订单 A123 到哪了？")

    assert "已发货" in turn.answer
    assert [record.name for record in turn.tool_calls] == ["get_order_status"]
    assert "SF1234567890" in turn.tool_calls[0].result
    assert turn.tool_calls[0].arguments == {"order_id": "A123"}
    # 工具确实被绑定给了模型（create_agent 内部调用 bind_tools）
    assert "get_order_status" in model.bound_tool_names


def test_agent_recovers_when_order_missing(offline_settings: Settings) -> None:
    """工具返回业务错误后，模型应该基于错误信息给出下一步建议，而不是崩溃。"""
    model = ScriptedToolCallingModel(
        responses=[
            _tool_call("get_order_status", {"order_id": "Z999"}),
            AIMessage(content="没有查到订单 Z999，请核对一下订单号（格式如 A123）。"),
        ]
    )
    agent = build_agent(settings=offline_settings, model=model, tools=_tools(offline_settings))

    turn = run_turn(agent, [], user_input="帮我查订单 Z999")

    assert "未找到订单" in turn.tool_calls[0].result
    assert "核对" in turn.answer


def test_pii_redacted_before_model(offline_settings: Settings) -> None:
    """邮箱在进入模型前必须脱敏（合规要求）。"""
    model = ScriptedToolCallingModel(responses=[AIMessage(content="好的，已记录。")])
    agent = build_agent(settings=offline_settings, model=model, tools=_tools(offline_settings))

    run_turn(agent, [], user_input="我的邮箱是 user@example.com，帮我查订单 A123")

    seen = " ".join(str(message.content) for message in model.seen_messages[0])
    assert "user@example.com" not in seen
    assert "REDACTED" in seen.upper()
