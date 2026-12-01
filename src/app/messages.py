"""消息工具函数。

LangChain 1.x 起，不同 provider 的 `message.content` 可能是：
- 纯字符串；或
- `[{"type": "text", "text": "..."}]` 这样的 content blocks 列表。

上层代码不应该到处写类型判断，所以集中到这里。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage


def message_text(message: BaseMessage) -> str:
    """从消息里取出纯文本（兼容 content blocks）。"""
    content = message.content
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []
    for block in content:  # type: ignore[union-attr]
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()


def truncate(text: str, limit: int = 120) -> str:
    """把长文本压成一行，用于 CLI/日志展示。"""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + "…"
