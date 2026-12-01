"""消息工具函数。

LangChain 1.x 起，不同 provider 的 `message.content` 可能是：
- 纯字符串；或
- `[{"type": "text", "text": "..."}]` 这样的 content blocks 列表。

上层代码不应该到处写类型判断，所以集中到这里。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage


def _content_text(message: BaseMessage) -> str:
    """取出原始文本（不裁剪）。"""
    content = message.content
    if isinstance(content, str):
        return content

    parts: list[str] = []
    for block in content:  # type: ignore[union-attr]
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def message_text(message: BaseMessage) -> str:
    """从消息里取出纯文本（兼容 content blocks），用于完整回答/日志。"""
    return _content_text(message).strip()


def message_delta_text(message: BaseMessage) -> str:
    """流式分片的文本提取：**不能 strip**。

    流式 token 是按分片到达的，换行/空格可能正好在分片边界上：
    如果每个分片都 strip，拼起来就会丢换行 → 前端渲染时列表、段落全粘连。
    完整回答（message_text）裁掉首尾没问题，分片必须原样保留。
    """
    return _content_text(message)


def truncate(text: str, limit: int = 120) -> str:
    """把长文本压成一行，用于 CLI/日志展示。"""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "…"
