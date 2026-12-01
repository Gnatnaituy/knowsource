"""Postgres checkpointer：让对话"断点续跑"。

=== checkpoint 到底是什么 ===

LangGraph 每执行完一个"超步"（super-step，可以理解为一批节点），
就把**完整状态快照**写进数据库，并用 `thread_id` 分组。
于是你可以：

- 同一 thread_id 多轮对话 → 每轮都在上一轮的完整状态上继续（不是靠拼 history）；
- 进程重启 / 换一个实例 → 用 thread_id 继续，状态还在；
- 在 interrupt 处暂停 → 审批后 `Command(resume=...)` 从暂停点继续执行；
- `get_state(thread_id)` 查看当前状态、`get_state_history` 回放历史（时间旅行）。

=== 表结构（自动创建） ===

`checkpointer.setup()` 会建 checkpoints / checkpoint_writes / checkpoint_blobs 等表。
不需要手写 DDL —— 但要知道**这些表里存的是完整对话状态**，
所以生产环境要注意加密/保留期/清理策略（对话里可能有敏感信息）。

=== 为什么用连接"上下文管理器" ===

PostgresSaver.from_conn_string 返回的是 contextmanager：它持有一个 psycopg 连接。
我们的进程要长期持有这个连接，所以用 ExitStack 把它"挂在进程生命周期上"，
而不是在每次请求里开/关。进程退出时由 ExitStack 统一关闭。
"""

from __future__ import annotations

from contextlib import AsyncExitStack, ExitStack

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.engine import make_url

from app.config import Settings, get_settings
from app.rag.store import StoreError

_saver: PostgresSaver | None = None
_stack = ExitStack()

_async_saver: AsyncPostgresSaver | None = None
_async_stack = AsyncExitStack()


def psycopg_dsn(database_url: str) -> str:
    """把 SQLAlchemy 风格 URL 转成 psycopg 能吃的 DSN。"""
    url = make_url(database_url).set(drivername="postgresql")
    return url.render_as_string(hide_password=False)


def get_checkpointer(settings: Settings | None = None) -> PostgresSaver:
    """进程级单例。首次调用会建表（setup），之后复用连接。"""
    global _saver
    if _saver is not None:
        return _saver

    s = settings or get_settings()
    try:
        manager = PostgresSaver.from_conn_string(psycopg_dsn(s.database_url))
        saver = _stack.enter_context(manager)
        saver.setup()
    except Exception as exc:  # noqa: BLE001
        raise StoreError(
            f"初始化 Postgres checkpointer 失败: {type(exc).__name__}: {exc}",
            hint="确认 `make db-up` 已启动数据库；或检查 DATABASE_URL",
            original=exc,
        ) from exc

    _saver = saver
    return saver


async def get_async_checkpointer(settings: Settings | None = None) -> AsyncPostgresSaver:
    """异步版 checkpointer（给 SSE 流式接口用）。

    为什么需要两个版本？
    LangGraph 的异步 API（astream_events / ainvoke）要求 async checkpointer；
    同步 API（invoke / stream）要求 sync checkpointer。两者写的是同一套表，
    所以 CLI（同步）和 API（异步流式）可以共享同一个 thread 的状态。
    """
    global _async_saver
    if _async_saver is not None:
        return _async_saver

    s = settings or get_settings()
    try:
        manager = AsyncPostgresSaver.from_conn_string(psycopg_dsn(s.database_url))
        saver = await _async_stack.enter_async_context(manager)
        await saver.setup()
    except Exception as exc:  # noqa: BLE001
        raise StoreError(
            f"初始化异步 checkpointer 失败: {type(exc).__name__}: {exc}",
            hint="确认 `make db-up` 已启动数据库",
            original=exc,
        ) from exc

    _async_saver = saver
    return saver


def reset_checkpointer() -> None:
    """关闭连接并清空单例（测试 / 运维重启用）。"""
    global _saver, _async_saver
    _stack.close()
    _saver = None
    _async_saver = None
