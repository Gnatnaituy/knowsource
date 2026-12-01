"""长期记忆：LangGraph Store 封装（跨会话、按用户隔离）。

=== 为什么长期记忆不能塞进对话历史 ===

1. 上下文窗口有限，历史越长越贵、越慢；
2. 换个会话就丢了（对话状态是按 thread 存的）；
3. 偏好类信息（"回答简短点"）不需要每轮都出现在对话里，但需要**每轮都影响行为**。

=== LangGraph 的两种记忆分工（面试常问） ===

| | Checkpointer | Store |
|---|---|---|
| 存什么 | 某个会话（thread）的完整状态 | 跨会话共享的长期信息 |
| 生命周期 | 会话级，会话结束可清理 | 用户级，长期保存 |
| 典型内容 | 消息、检索结果、流程状态 | 用户偏好、画像、稳定事实 |
| 本工程 | `app/graph/checkpoint.py` | 本文件 |

=== 实现方式 ===

`namespace = ("memories", user_id)` —— 用 namespace 天然做用户隔离，不需要额外加字段过滤。
开发/测试用 `InMemoryStore`；生产用 `PostgresStore`（带向量索引，支持语义检索）。
两者接口一致（`BaseStore`），所以业务代码不需要区分。
"""

from __future__ import annotations

import logging
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.config import Settings, get_settings
from app.embeddings import get_embeddings
from app.errors import AppError

logger = logging.getLogger(__name__)

_NAMESPACE = ("memories",)
_stack = ExitStack()
_memory_store: MemoryStore | None = None


class MemoryError(AppError):
    """记忆存取失败。"""


@dataclass(frozen=True)
class MemoryItem:
    key: str
    text: str
    category: str
    created_at: str
    score: float | None = None


class MemoryStore:
    """长期记忆的读写封装。"""

    def __init__(self, store: BaseStore, *, top_k: int = 5) -> None:
        self._store = store
        self._top_k = top_k

    @staticmethod
    def namespace(user_id: str) -> tuple[str, ...]:
        return (*_NAMESPACE, user_id)

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    def remember(
        self,
        user_id: str,
        text: str,
        *,
        category: str = "preference",
        key: str | None = None,
    ) -> MemoryItem:
        """保存一条长期记忆。

        不做向量化的"自动去重"：真实场景下用户可能改主意（"以后还是用表格吧"），
        宁可保留多条并让检索排序决定，也不要在写入时静默覆盖历史。
        纠错靠显式删除（forget）或后续版本做冲突检测。
        """
        text = text.strip()
        if not text:
            raise MemoryError("记忆内容不能为空")

        item_key = key or f"mem-{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        value = {"text": text, "category": category, "created_at": created_at}
        try:
            self._store.put(self.namespace(user_id), item_key, value)
        except Exception as exc:  # noqa: BLE001
            raise MemoryError(f"写入长期记忆失败: {type(exc).__name__}: {exc}") from exc

        return MemoryItem(key=item_key, text=text, category=category, created_at=created_at)

    def forget(self, user_id: str, key: str) -> bool:
        try:
            self._store.delete(self.namespace(user_id), key)
        except Exception as exc:  # noqa: BLE001
            raise MemoryError(f"删除记忆失败: {type(exc).__name__}: {exc}") from exc
        return True

    def clear(self, user_id: str) -> int:
        removed = 0
        for item in self.list_all(user_id, limit=1000):
            self.forget(user_id, item.key)
            removed += 1
        return removed

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def recall(
        self,
        user_id: str,
        query: str | None = None,
        *,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        """检索长期记忆。

        有 query 时走语义检索（Store 的向量索引）；失败则回退为"列出最近记忆"。
        回退不是偷懒：记忆服务挂了不应该让整个对话 500，最多是"这次没记住上下文"。
        """
        top = limit or self._top_k
        items: list[Any] | None = None

        try:
            if query:
                items = self._store.search(self.namespace(user_id), query=query, limit=top)
            else:
                items = self._store.search(self.namespace(user_id), limit=top)
        except Exception as exc:  # noqa: BLE001
            logger.warning("记忆语义检索失败，回退为列出: %s", exc)

        if items is None:
            try:
                items = self._store.search(self.namespace(user_id), limit=max(top, 20))
            except Exception:  # noqa: BLE001
                return []

        return [self._to_item(item) for item in items][:top]

    def list_all(self, user_id: str, *, limit: int = 100) -> list[MemoryItem]:
        return self.recall(user_id, query=None, limit=limit)

    def count(self, user_id: str) -> int:
        return len(self.list_all(user_id, limit=1000))

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    @staticmethod
    def _to_item(item: Any) -> MemoryItem:
        value = dict(getattr(item, "value", {}) or {})
        return MemoryItem(
            key=str(getattr(item, "key", "")),
            text=str(value.get("text", "")),
            category=str(value.get("category", "fact")),
            created_at=str(value.get("created_at", "")),
            score=getattr(item, "score", None),
        )


def _index_config(settings: Settings) -> dict[str, Any]:
    """向量索引配置：让 Store 支持语义检索（memory 查询）。"""
    return {
        "dims": settings.qwen_embedding_dim,
        "embed": get_embeddings(settings),
        "fields": ["text"],
    }


def build_memory_store(settings: Settings) -> MemoryStore:
    """按配置构建（测试可直接调用，避免单例污染）。"""
    if settings.memory_backend == "memory":
        return MemoryStore(
            InMemoryStore(index=_index_config(settings)), top_k=settings.memory_top_k
        )

    from langgraph.store.postgres import PostgresStore

    from app.graph.checkpoint import psycopg_dsn

    try:
        manager = PostgresStore.from_conn_string(
            psycopg_dsn(settings.database_url), index=_index_config(settings)
        )
        store = _stack.enter_context(manager)
        if hasattr(store, "setup"):
            store.setup()
    except Exception as exc:  # noqa: BLE001
        raise MemoryError(
            f"初始化 Postgres 记忆库失败: {type(exc).__name__}: {exc}",
            hint="确认 make db-up 已启动；或设置 MEMORY_BACKEND=memory 用进程内记忆",
        ) from exc

    return MemoryStore(store, top_k=settings.memory_top_k)


def get_memory_store(settings: Settings | None = None) -> MemoryStore:
    """进程级单例（生产用 PostgresStore）。"""
    global _memory_store
    if _memory_store is None:
        _memory_store = build_memory_store(settings or get_settings())
    return _memory_store


def reset_memory_store() -> None:
    """测试 / 运维用：重置单例（下次重新连）。"""
    global _memory_store
    _memory_store = None
