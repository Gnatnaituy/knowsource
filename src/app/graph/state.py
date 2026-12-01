"""图状态定义。

=== LangGraph 的状态设计要点 ===

1. **状态是"整个图的共享内存"**：每个节点读它、返回增量更新。
2. **列表字段用 reducer**：`messages` 用 `add_messages`（追加 + 按 id 去重），
   `steps` 用 `operator.add`（追加）。没有 reducer 的字段是"覆盖"语义。
3. **只存必要的东西**：不要把大对象（比如整个 Document）塞进状态，
   checkpoint 会把状态序列化进数据库，越大越慢。所以 `retrieved` 存精简 dict。
4. **状态字段命名要能自解释**：`route / search_query / attempts / grade_ok`，
   看名字就知道流程走到哪了。

注意：HITL 的"待审批动作"不在状态里——它由 LangGraph 的 interrupt 机制挂在
图的 checkpoint 上（见 service.py 里对 `__interrupt__` 的解析）。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

# 需要先检索再回答的路由类型
RETRIEVAL_ROUTES = frozenset({"knowledge", "action"})


class ChatState(TypedDict, total=False):
    """一次对话在图中流转的完整状态。"""

    # 对话消息（带 reducer：追加而不是覆盖）
    messages: Annotated[list[BaseMessage], add_messages]
    # 路由结果：knowledge / order / action / chat
    route: str
    # 实际用于检索的 query（可能被 rewrite 节点改写）
    search_query: str
    # 检索到的片段（精简后的 dict，便于序列化和引用校验）
    retrieved: list[dict[str, Any]]
    # 相关性评分结果
    grade_ok: bool
    # 检索-改写循环已进行的次数
    attempts: int
    # 节点执行轨迹（教学/调试：能看到图到底走了哪条路径）
    steps: Annotated[list[str], operator.add]
    # 引用校验结果：None=无需校验
    citation_ok: bool | None
    # 当前用户（长期记忆按它隔离；同一用户可开多个会话）
    user_id: str
    # 本轮注入的长期记忆（偏好/画像/稳定事实）
    memories: list[dict[str, Any]]
    # 对话摘要（短期记忆压缩产物；为空表示未压缩）
    summary: str


def last_human_text(messages: list[BaseMessage]) -> str:
    """取最近一条用户消息的纯文本。"""
    from app.messages import message_text

    for message in reversed(messages):
        if message.type == "human":
            return message_text(message)
    return ""


def last_ai_text(messages: list[BaseMessage]) -> str:
    """取最近一条有文本的 AI 消息（可能就是最终回答）。"""
    from app.messages import message_text

    for message in reversed(messages):
        if message.type == "ai":
            text = message_text(message)
            if text:
                return text
    return ""
