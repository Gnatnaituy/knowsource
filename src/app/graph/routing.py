"""路由 / 评分 / 改写：图里三个"需要 LLM 判断"的节点。

=== 为什么不把这些判断塞进 prompt 让 agent 自己决定？ ===

因为"要不要检索、检索结果够不够好、要不要换个问法"是**流程控制**，
让模型在自由对话里做，会导致：同一问题有时查库有时不查、检索差也硬答、
评测时无法复现。把它们抽成图中独立的、可替换的节点，就能：
- 单测里注入固定判断（离线、确定）；
- 上线后单独监控每个判断的准确率；
- A/B 不同 prompt 而不影响其他环节。

=== 结构化输出（structured output） ===

三个函数都用 `with_structured_output(PydanticModel)`：
模型被约束成"必须返回符合 schema 的 JSON"。这比"让它输出 JSON 再解析"可靠得多，
也是 function calling 最实用的用法之一。
"""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm import get_chat_model
from app.messages import message_text

logger = logging.getLogger(__name__)


class RouteDecision(BaseModel):
    """路由判断：这个问题该走哪条路径。"""

    route: Literal["knowledge", "order", "action", "chat"] = Field(
        description=(
            "knowledge=产品/政策/制度等文档类问题；order=查具体订单或物流；"
            "action=要求建工单/投诉/售后处理；chat=问候闲聊"
        )
    )
    reason: str = Field(default="", description="一句话说明判断依据")


class GradeDecision(BaseModel):
    """检索结果相关性判断。"""

    relevant: bool = Field(description="检索到的资料是否足以回答用户问题")
    reason: str = Field(default="", description="判断依据")


_ROUTE_SYSTEM = """你是客服系统的路由器。根据用户最后一条消息和最近对话，判断走哪条路径：

- knowledge：产品参数、售后政策、物流规则、员工制度等"文档里有答案"的问题
- order：查询具体订单状态、物流进度、退款进度（通常带订单号）
- action：明确要求创建工单、投诉、报修、售后处理
- chat：问候、闲聊、感谢、与业务无关

只输出结构化结果，不要解释太多。"""

_GRADE_SYSTEM = """你是检索质量评审员。判断【检索到的资料】是否足以回答【用户问题】。

判定标准：
- relevant=true：资料中直接包含回答问题所需的事实（数字、条款、参数）；
- relevant=false：资料主题不相关、或缺少关键事实（例如问年假但资料都是退货政策）。

宁可判 false，也不要让模型基于不相关资料硬答。"""

_REWRITE_SYSTEM = """用户的问题在知识库中检索效果不好。请把问题改写成一个更适合检索的查询：

- 保留所有关键名词、型号、数字；
- 补充同义词或更正式的说法（例如"钱什么时候退" → "退款到账时间 时效"）；
- 不要回答问题，只输出改写后的查询语句本身（一行）。"""


_SUMMARY_SYSTEM = """你是对话压缩器。把【已有摘要】和【待压缩对话】合并成一段新的摘要。

要求：
- 不超过 200 字；
- 保留：用户目标、已确认的事实（订单号/金额/时间）、用户偏好、未完成的待办；
- 丢弃：寒暄、重复内容、已解决的中间过程；
- 只输出摘要正文，不要加标题或解释。"""


def llm_summarize(
    previous_summary: str,
    messages: list[BaseMessage],
    settings: Settings | None = None,
) -> str:
    """短期记忆压缩：把早期消息压成一段摘要。"""
    s = settings or get_settings()
    if not messages:
        return previous_summary.strip()

    transcript = "\n".join(f"{message.type}: {message_text(message)[:300]}" for message in messages)
    prompt = f"【已有摘要】\n{previous_summary or '无'}\n\n【待压缩对话】\n{transcript}"
    model = get_chat_model(s, temperature=0)
    response = model.invoke([SystemMessage(content=_SUMMARY_SYSTEM), HumanMessage(content=prompt)])
    return message_text(response).strip()


def _recent_context(messages: list[BaseMessage], limit: int = 4) -> str:
    """取最近几条消息作为路由的上下文（多轮追问需要）。"""
    recent = messages[-limit:]
    return "\n".join(f"{message.type}: {message_text(message)[:120]}" for message in recent)


def llm_route(messages: list[BaseMessage], settings: Settings | None = None) -> RouteDecision:
    s = settings or get_settings()
    model = get_chat_model(s, temperature=0).with_structured_output(RouteDecision)
    prompt: list[BaseMessage] = [
        SystemMessage(content=_ROUTE_SYSTEM),
        HumanMessage(content=f"最近对话：\n{_recent_context(messages)}"),
    ]
    return model.invoke(prompt)  # type: ignore[return-value]


def llm_grade(
    question: str,
    documents: list[dict],
    settings: Settings | None = None,
) -> GradeDecision:
    s = settings or get_settings()
    model = get_chat_model(s, temperature=0).with_structured_output(GradeDecision)
    excerpts = "\n\n".join(
        f"[{index}] {doc.get('text', '')[:400]}" for index, doc in enumerate(documents, start=1)
    )
    prompt: list[BaseMessage] = [
        SystemMessage(content=_GRADE_SYSTEM),
        HumanMessage(content=f"【用户问题】{question}\n\n【检索到的资料】\n{excerpts}"),
    ]
    return model.invoke(prompt)  # type: ignore[return-value]


def llm_rewrite(question: str, settings: Settings | None = None) -> str:
    s = settings or get_settings()
    model = get_chat_model(s, temperature=0)
    response = model.invoke(
        [SystemMessage(content=_REWRITE_SYSTEM), HumanMessage(content=question)]
    )
    rewritten = message_text(response).strip()
    return rewritten or question
