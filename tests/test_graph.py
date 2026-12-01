"""M4 测试：LangGraph 工作流（离线、确定性）。

覆盖：
- 路由分支：knowledge 先检索、order 不检索；
- 检索评分失败 → 改写重查（最多一次）；
- HITL：create_ticket 触发 interrupt，approve 后执行、reject 后不执行；
- 持久化：同一 checkpointer 下换一个图实例仍能读到会话状态；
- 流式：stream() 产出 thread/node/done 事件；
- 引用校验：编号越界判失败。
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.business import BusinessBackend, Order, OrderItem
from app.config import Settings
from app.graph.build import build_graph
from app.graph.routing import GradeDecision, RouteDecision
from app.graph.service import ChatService
from app.rag import bm25
from tests.fakes import ScriptedToolCallingModel, StubStore


def _documents() -> list[Document]:
    return [
        Document(
            page_content="便携充电宝 P2 整机保修 12 个月，配件保修 3 个月。",
            metadata={"source": "产品-便携充电宝P2用户手册.pdf", "page": 3, "chunk_index": 0},
        )
    ]


def _backend() -> BusinessBackend:
    order = Order(
        order_id="A123",
        status="已发货",
        carrier="顺丰速运",
        tracking_no="SF1234567890",
        items=[OrderItem(name="星海智能音箱 S1", qty=1)],
        amount=499.0,
        created_at="2026-11-28 14:02",
        estimated_delivery="2026-12-02",
        latest_event="2026-12-01 09:12 快件已到达【上海转运中心】",
    )
    return BusinessBackend(orders={"A123": order})


def _build(
    settings: Settings,
    responses: list[AIMessage],
    *,
    route: str = "knowledge",
    grader=None,
    saver=None,
    backend: BusinessBackend | None = None,
    memory=None,
    summarizer=None,
) -> ChatService:
    service, _ = _build_pair(
        settings,
        responses,
        route=route,
        grader=grader,
        saver=saver,
        backend=backend,
        memory=memory,
        summarizer=summarizer,
    )
    return service


def _build_pair(
    settings: Settings,
    responses: list[AIMessage],
    *,
    route: str = "knowledge",
    grader=None,
    saver=None,
    backend: BusinessBackend | None = None,
    memory=None,
    summarizer=None,
):
    bm25.clear_cache()
    model = ScriptedToolCallingModel(responses=responses)
    graph = build_graph(
        settings=settings,
        checkpointer=saver or InMemorySaver(),
        model=model,
        store=StubStore(_documents()),
        backend=backend or _backend(),
        memory_store=memory,
        summarizer=summarizer,
        router=lambda messages: RouteDecision(route=route),
        grader=grader or (lambda question, documents: GradeDecision(relevant=True)),
        rewriter=lambda question: question + "（改写）",
    )
    return ChatService(graph=graph, settings=settings), model


def _tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


# ======================================================================
# 分支与流程
# ======================================================================
def test_knowledge_path_runs_retrieve_grade_verify(offline_settings: Settings) -> None:
    service = _build(offline_settings, [AIMessage(content="充电宝整机保修 12 个月 [1]。")])

    result = service.start("充电宝保修多久？", thread_id="t-knowledge")

    assert result.status == "completed"
    assert result.steps == [
        "route:knowledge",
        "memory:load:0",
        "retrieve:1",
        "grade:relevant",
        "context:injected",
        "compact:skip",
        "verify:ok",
    ]
    assert result.citation_ok is True
    assert len(result.retrieved) == 1
    assert "12 个月" in result.answer


def test_irrelevant_retrieval_triggers_rewrite_once(offline_settings: Settings) -> None:
    calls = {"count": 0}

    def stateful_grader(question: str, documents: list[dict]) -> GradeDecision:
        calls["count"] += 1
        return GradeDecision(relevant=calls["count"] > 1)

    service = _build(
        offline_settings,
        [AIMessage(content="资料不足，无法确定 [1]。")],
        grader=stateful_grader,
    )

    result = service.start("公司年会什么时候举办？", thread_id="t-rewrite")

    assert "rewrite" in result.steps
    assert result.steps.count("retrieve:1") == 2  # 改写后重查了一次
    assert result.steps.count("grade:irrelevant") == 1
    assert result.steps[-1] == "verify:ok"


def test_rewrite_is_capped(offline_settings: Settings) -> None:
    """评分一直失败也不能无限改写：最多一次，然后带资料去回答。"""
    service = _build(
        offline_settings,
        [AIMessage(content="根据现有资料无法确定 [1]。")],
        grader=lambda question, documents: GradeDecision(relevant=False),
    )

    result = service.start("公司年会什么时候举办？", thread_id="t-cap")

    assert result.steps.count("rewrite") == 1
    assert result.steps.count("grade:irrelevant") == 2
    assert result.status == "completed"


def test_order_route_skips_retrieval(offline_settings: Settings) -> None:
    service = _build(
        offline_settings,
        [
            _tool_call("get_order_status", {"order_id": "A123"}),
            AIMessage(content="订单 A123 已发货，预计 12 月 2 日送达。"),
        ],
        route="order",
    )

    result = service.start("订单 A123 到哪了？", thread_id="t-order")

    assert result.status == "completed"
    assert all(not step.startswith("retrieve") for step in result.steps)
    assert result.citation_ok is None  # 非知识类回答不要求引用
    assert "已发货" in result.answer


def test_verify_fails_for_out_of_range_citation(offline_settings: Settings) -> None:
    service = _build(offline_settings, [AIMessage(content="保修 12 个月 [5]。")])

    result = service.start("充电宝保修多久？", thread_id="t-bad-cite")

    assert result.citation_ok is False
    assert result.steps[-1] == "verify:fail"


# ======================================================================
# 人工审批
# ======================================================================
def test_create_ticket_interrupts_until_approved(offline_settings: Settings) -> None:
    backend = _backend()
    service = _build(
        offline_settings,
        [
            _tool_call(
                "create_ticket",
                {"order_id": "A123", "issue": "商品划痕申请换货", "priority": "high"},
            ),
            AIMessage(content="工单已创建，客服会尽快联系您。"),
        ],
        route="action",
        backend=backend,
    )

    result = service.start("帮我给 A123 建工单", thread_id="t-approve")

    assert result.status == "interrupted"
    assert len(result.pending_actions) == 1
    action = result.pending_actions[0]
    assert action.name == "create_ticket"
    assert action.arguments["order_id"] == "A123"
    assert "approve" in action.allowed_decisions
    assert backend.tickets == []  # 审批前绝不产生副作用

    thread = service.get_thread("t-approve")
    assert thread["interrupted"] is True
    assert thread["next"] == ["agent"]

    resumed = service.resume("t-approve", decision="approve")

    assert resumed.status == "completed"
    assert len(backend.tickets) == 1
    assert backend.tickets[0].priority == "high"
    assert "工单" in resumed.answer


def test_reject_does_not_execute_action(offline_settings: Settings) -> None:
    backend = _backend()
    service = _build(
        offline_settings,
        [
            _tool_call("create_ticket", {"order_id": "A123", "issue": "商品划痕申请换货"}),
            AIMessage(content="好的，已取消工单创建。"),
        ],
        route="action",
        backend=backend,
    )

    result = service.start("帮我给 A123 建工单", thread_id="t-reject")
    assert result.status == "interrupted"

    resumed = service.resume("t-reject", decision="reject", message="用户不想建单了")

    assert resumed.status == "completed"
    assert backend.tickets == []
    assert "取消" in resumed.answer


# ======================================================================
# 持久化与流式
# ======================================================================
def test_thread_state_survives_new_graph_instance(offline_settings: Settings) -> None:
    """同一 checkpointer 下，换一个编译后的图实例仍能读到会话状态。"""
    saver = InMemorySaver()
    service_a = _build(
        offline_settings,
        [AIMessage(content="充电宝整机保修 12 个月 [1]。")],
        saver=saver,
    )
    service_a.start("充电宝保修多久？", thread_id="persist-1")

    service_b = _build(offline_settings, [], saver=saver)
    thread = service_b.get_thread("persist-1")

    assert thread["message_count"] >= 3  # human + system(上下文) + ai
    assert thread["citation_ok"] is True
    assert "route:knowledge" in thread["steps"]
    assert thread["interrupted"] is False


def test_stream_emits_progress_and_done(offline_settings: Settings) -> None:
    service = _build(offline_settings, [AIMessage(content="充电宝整机保修 12 个月 [1]。")])

    events = list(service.stream("充电宝保修多久？", thread_id="t-stream"))

    kinds = [event["event"] for event in events]
    assert kinds[0] == "thread"
    assert "node" in kinds
    assert "done" in kinds
    done = next(event for event in events if event["event"] == "done")
    assert "12 个月" in done["answer"]
    assert done["thread_id"] == "t-stream"


async def test_astream_emits_token_level_events(offline_settings: Settings) -> None:
    """异步流式：能穿透 agent 子图拿到 token（而不是整段回答）。"""
    service = _build(offline_settings, [AIMessage(content="充电宝整机保修 12 个月 [1]。")])

    events = [event async for event in service.astream("充电宝保修多久？", thread_id="t-async")]

    kinds = [event["event"] for event in events]
    assert kinds[0] == "thread"
    assert "node" in kinds
    assert "token" in kinds, "应该拿到 token 级事件（agent 子图内）"
    assert "done" in kinds

    tokens = "".join(event["text"] for event in events if event["event"] == "token")
    assert "12 个月" in tokens
    assert len([event for event in events if event["event"] == "token"]) > 1

    # 关键回归：流式分片必须保留换行/空格（否则前端 Markdown 列表会粘连）
    assert tokens == "充电宝整机保修 12 个月 [1]。"
    assert "\n\n- " not in tokens  # 本例无列表，但空白不能被 strip


async def test_astream_preserves_newlines_and_markdown(offline_settings: Settings) -> None:
    markdown = "结论第一行。\n\n- 要点一：A123\n- 要点二：已发货\n\n补充说明。"
    service = _build(offline_settings, [AIMessage(content=markdown)])

    events = [event async for event in service.astream("测试", thread_id="t-fmt")]
    tokens = "".join(event["text"] for event in events if event["event"] == "token")

    assert tokens == markdown
    assert tokens.count("\n") == 5
