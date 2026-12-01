"""工具定义：function calling 的"接口契约"。

=== 工具描述就是给模型看的 API 文档 ===

模型会不会选一个工具、参数填得对不对，几乎完全取决于三样东西：
1. **工具名**：动词 + 名词，语义明确（`get_order_status` 好过 `order_query`）；
2. **docstring**：说清"什么时候用、什么时候别用"；
3. **参数 schema**：`Field(description=...)` 里写格式、取值范围、示例。

写得含糊的典型症状：该查知识库时模型直接编答案、订单号传成"我的订单"、
`top_k` 传 100。**工具描述写得越像一份好文档，Agent 越可靠。**

=== 错误处理原则（很重要） ===

- **业务错误不要 raise**：订单不存在、参数不合法，返回可读文本，
  让模型自己决定怎么跟用户解释。抛异常会打断 agent 循环，用户只看到"出错了"。
- **基础设施错误才 raise**：网络超时、鉴权失败，交给 `ToolRetryMiddleware` 重试 /
  上层兜底。区分这两类错误，是工具层设计的核心。
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.agent.business import BusinessBackend, OrderNotFound, get_backend
from app.config import Settings, get_settings
from app.memory.store import MemoryStore
from app.rag.pipeline import retrieve
from app.rag.prompts import format_context
from app.rag.store import KnowledgeStore, get_store


# ======================================================================
# 参数 schema
# ======================================================================
class SearchKnowledgeBaseInput(BaseModel):
    query: str = Field(
        description=(
            "检索用的自然语言问题。保留用户原话里的关键名词、型号和数字"
            "（如「退款几天到账」「智能音箱 S1 保修期」），不要加客套话。"
        ),
        min_length=1,
        max_length=500,
    )
    top_k: int = Field(default=5, ge=1, le=10, description="返回的片段数量，默认 5")


class GetOrderStatusInput(BaseModel):
    order_id: str = Field(
        description="订单号，字母+数字，例如 A123、B456。必须是用户明确提供的，不要猜测",
        pattern=r"^[A-Za-z]?\d{3,10}$",
    )


class SaveMemoryInput(BaseModel):
    text: str = Field(
        description=(
            "要长期记住的用户信息，一句话。例如「用户偏好简短回答，不要表格」"
            "「用户常用收货城市是上海」「用户的常用订单号是 A123」"
        ),
        min_length=2,
        max_length=300,
    )
    category: Literal["preference", "profile", "fact"] = Field(
        default="preference",
        description="preference=回答偏好；profile=身份画像（地区/角色）；fact=稳定事实（常用订单号等）",
    )


class CreateTicketInput(BaseModel):
    order_id: str = Field(
        description="关联的订单号，例如 A123。用于售后/投诉工单",
        pattern=r"^[A-Za-z]?\d{3,10}$",
    )
    issue: str = Field(
        min_length=5,
        max_length=500,
        description="问题描述：包含用户诉求 + 已核实的事实（如订单号、商品、时间）",
    )
    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="优先级：high=资金/安全/时效紧急；medium=一般售后；low=咨询类",
    )


# ======================================================================
# 工具工厂
# ======================================================================
def build_tools(
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    backend: BusinessBackend | None = None,
    memory: MemoryStore | None = None,
    include_search: bool = True,
) -> list[BaseTool]:
    """构建工具列表，依赖可注入（方便测试与替换）。

    Args:
        include_search: 是否包含知识库检索工具。
            M4 的图工作流由"图"负责检索（controlled RAG），因此传 False；
            M3 的 CLI Agent 自己决定是否检索（agentic RAG），保持 True。
    """
    s = settings or get_settings()
    business = backend or get_backend()
    tools: list[BaseTool] = []

    if include_search:
        knowledge_store = store or get_store()

        @tool("search_knowledge_base", args_schema=SearchKnowledgeBaseInput)
        def search_knowledge_base(query: str, top_k: int = 5) -> str:
            """检索企业知识库（产品手册、售后政策、物流规则、员工制度等）。

            适用于：政策条款、产品参数、保修售后规则、流程说明等"文档里有答案"的问题。
            不适用于：订单状态、物流进度、用户个人数据 —— 那些请用订单相关工具。
            """
            hits = retrieve(query, settings=s, store=knowledge_store, top_k=top_k)
            if not hits:
                return (
                    "知识库中没有检索到相关资料。请如实告诉用户「根据现有资料无法确定」，"
                    "不要用你自己的知识编造答案。"
                )
            documents = [
                Document(
                    page_content=chunk.text,
                    metadata={
                        "source": chunk.source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                    },
                )
                for chunk in hits
            ]
            context = format_context(documents, max_chars=s.rag_max_context_chars)
            return (
                "以下是从知识库检索到的资料。回答时必须用 [1][2] 这样的编号标注引用，"
                "且只能使用这些资料中的信息：\n\n" + context
            )

        tools.append(search_knowledge_base)

    @tool("get_order_status", args_schema=GetOrderStatusInput)
    def get_order_status(order_id: str) -> str:
        """查询订单状态与物流信息。

        用户询问「我的订单到哪了」「发货了吗」「物流怎么不动了」「退款进度」时使用。
        必须传入订单号；如果用户没给订单号，先追问，不要自己编一个。
        """
        try:
            order = business.get_order(order_id)
        except OrderNotFound:
            return (
                f"未找到订单 {order_id}。可能原因：订单号输错，或该订单不属于当前用户。"
                "请让用户核对订单号（格式如 A123），不要猜测订单信息。"
            )
        return order.summary()

    @tool("create_ticket", args_schema=CreateTicketInput)
    def create_ticket(order_id: str, issue: str, priority: str = "medium") -> str:
        """为用户创建售后/投诉工单。

        适用于：商品质量问题、发货异常、退款纠纷等需要人工跟进的事项。
        创建前应确认订单号；创建后把工单号告诉用户。
        注意：咨询类问题（如「退款政策是什么」）不需要建工单。
        """
        try:
            ticket = business.create_ticket(order_id, issue, priority)
        except OrderNotFound:
            return (
                f"无法创建工单：订单 {order_id} 不存在。"
                "请让用户核对订单号后再试，或改用咨询方式回答。"
            )
        return (
            "工单创建成功：\n"
            f"工单号：{ticket.ticket_id}\n"
            f"订单号：{ticket.order_id}\n"
            f"问题描述：{ticket.issue}\n"
            f"优先级：{ticket.priority}\n"
            f"状态：{ticket.status}"
        )

    tools.extend([get_order_status, create_ticket])

    if memory is not None:

        @tool("save_memory", args_schema=SaveMemoryInput)
        def save_memory(
            text: str,
            config: RunnableConfig,
            category: str = "preference",
        ) -> str:
            """把用户的长期偏好/稳定信息写入长期记忆（跨会话生效）。

            只在用户表达**长期有效**的信息时使用：回答偏好（"简短点""不要表格"）、
            身份画像（所在城市/角色）、稳定事实（常用订单号）。
            不要保存一次性信息，绝不保存密码、验证码、证件号、银行卡号。
            """
            configurable: dict[str, Any] = config.get("configurable") or {}  # type: ignore[attr-defined]
            user_id = str(configurable.get("user_id") or "")
            if not user_id:
                return "保存失败：缺少用户标识（user_id），无法确定记忆归属。"

            item = memory.remember(user_id, text, category=str(category))
            return f"已写入长期记忆（{item.category}）：{item.text}"

        tools.append(save_memory)

    return tools


def build_graph_tools(
    *,
    settings: Settings | None = None,
    backend: BusinessBackend | None = None,
    memory: MemoryStore | None = None,
) -> list[BaseTool]:
    """图工作流专用工具集：检索由图负责；可选的长期记忆写入工具。"""
    return build_tools(settings=settings, backend=backend, memory=memory, include_search=False)
