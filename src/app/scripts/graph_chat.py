"""LangGraph 工作流 CLI（M4 版：图编排 + 人工审批 + 断点续跑）。

用法：
    make chat-graph                       # 交互式（遇到 create_ticket 会暂停等审批）
    uv run python -m app.scripts.graph_chat "充电宝保修多久？"
    uv run python -m app.scripts.graph_chat --thread thread-abc123 "继续"   # 接续已有会话

与 M3 的 chat.py 区别：
- chat.py = agentic：模型自己决定要不要检索（工具调用）；
- graph_chat.py = controlled：图先路由/检索/评分，agent 只负责作答与查订单/建工单，
  建工单必须人工审批，且对话状态存在 Postgres 里（重启/换进程可续）。
"""

from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.errors import AppError
from app.graph.service import ChatService, PendingAction, TurnResult
from app.memory.store import get_memory_store

console = Console()


def _print_pending(actions: list[PendingAction]) -> None:
    if not actions:
        return
    table = Table(title="⏸ 需要人工审批", title_style="bold yellow", show_header=True)
    table.add_column("#", justify="right", width=2)
    table.add_column("动作", width=18)
    table.add_column("参数", overflow="fold")
    table.add_column("可执行", width=24)
    for index, action in enumerate(actions, start=1):
        table.add_row(
            str(index),
            action.name,
            json.dumps(action.arguments, ensure_ascii=False),
            "/".join(action.allowed_decisions),
        )
    console.print(table)


def _print_turn(result: TurnResult, *, show_steps: bool = True) -> None:
    if show_steps and result.steps:
        console.print(f"[dim]路径：{' → '.join(result.steps)}[/dim]")

    if result.interrupted:
        _print_pending(result.pending_actions)
        return

    citation = (
        "引用校验：通过"
        if result.citation_ok is True
        else ("引用校验：未通过" if result.citation_ok is False else "")
    )
    title = f"[bold]回答[/bold]（{result.latency_ms} ms"
    title += f" · {citation})" if citation else ")"
    console.print(Panel(result.answer, title=title, border_style="green"))


def _print_memories(user_id: str) -> None:
    items = get_memory_store().list_all(user_id)
    if not items:
        console.print(f"[dim]用户 {user_id} 还没有长期记忆[/dim]")
        return
    table = Table(title=f"长期记忆（user_id={user_id}）", show_header=True)
    table.add_column("key", width=20)
    table.add_column("类型", width=10)
    table.add_column("内容", overflow="fold")
    for item in items:
        table.add_row(item.key, item.category, item.text)
    console.print(table)


def _handle_approval(service: ChatService, thread_id: str) -> TurnResult | None:
    """交互式审批：y=批准，n=拒绝，其它=跳过。"""
    result = service.get_thread(thread_id)
    actions = result.get("pending_actions") or []
    if not actions:
        console.print("[yellow]当前没有待审批动作[/yellow]")
        return None

    action = actions[0]
    console.print(
        Panel(
            f"工具：[bold]{action['name']}[/bold]\n"
            f"参数：{json.dumps(action['arguments'], ensure_ascii=False)}",
            title="待审批动作",
            border_style="yellow",
        )
    )
    answer = console.input("[bold yellow]批准执行？(y/n) > [/bold yellow]").strip().lower()
    if answer in ("y", "yes"):
        return service.resume(thread_id, decision="approve")
    if answer in ("n", "no"):
        return service.resume(thread_id, decision="reject")
    console.print("[dim]已跳过（动作仍挂起，可再次 /approve）[/dim]")
    return None


def _run_interactive(thread_id: str | None, *, show_steps: bool, user_id: str = "demo-user") -> int:
    service = ChatService()
    tid = thread_id

    console.print(
        Panel.fit(
            "[bold cyan]LangGraph 工作流客服[/bold cyan]\n"
            "命令：/approve 审批 · /state 会话状态 · /memories 长期记忆\n"
            "      /new 新会话 · /exit 退出\n"
            f"当前用户：{user_id}",
            border_style="cyan",
        )
    )

    while True:
        try:
            user_input = console.input("[bold blue]你 > [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]再见[/dim]")
            return 0

        if not user_input:
            continue
        if user_input.startswith("/"):
            command = user_input.lower()
            if command in ("/exit", "/quit"):
                return 0
            if command == "/state":
                if tid:
                    console.print(json.dumps(service.get_thread(tid), ensure_ascii=False, indent=2))
                else:
                    console.print("[dim]当前还没有会话[/dim]")
                continue
            if command == "/approve":
                if not tid:
                    console.print("[dim]当前没有会话[/dim]")
                    continue
                resolved = _handle_approval(service, tid)
                if resolved is not None:
                    _print_turn(resolved, show_steps=show_steps)
                continue
            if command in ("/memories", "/memory"):
                _print_memories(user_id)
                continue
            if command == "/new":
                tid = None
                console.print("[yellow]已开始新会话（下一个问题会创建新 thread）[/yellow]")
                continue
            console.print("[yellow]未知命令，可用：/approve /state /new /exit[/yellow]")
            continue

        try:
            result = service.start(user_input, thread_id=tid, user_id=user_id)
        except AppError as exc:
            console.print(f"[red]✗ {exc}[/red]")
            continue
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]✗ {type(exc).__name__}: {exc}[/red]")
            continue

        tid = result.thread_id
        console.print(f"[dim]thread: {tid}[/dim]")
        _print_turn(result, show_steps=show_steps)

        # 需要审批时直接进入交互审批，学习路径更顺
        while result.interrupted:
            resolved = _handle_approval(service, result.thread_id)
            if resolved is None:
                break
            _print_turn(resolved, show_steps=show_steps)
            result = resolved
        console.print()


def _run_once(
    message: str, *, thread_id: str | None, as_json: bool, user_id: str = "demo-user"
) -> int:
    service = ChatService()
    try:
        result = service.start(message, thread_id=thread_id, user_id=user_id)
    except AppError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        return 1
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]✗ {type(exc).__name__}: {exc}[/red]")
        return 1

    if as_json:
        print(
            json.dumps(
                {
                    "thread_id": result.thread_id,
                    "user_id": user_id,
                    "status": result.status,
                    "answer": result.answer,
                    "steps": result.steps,
                    "citation_ok": result.citation_ok,
                    "pending_actions": [a.__dict__ for a in result.pending_actions],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    _print_turn(result)
    console.print(f"[dim]thread_id = {result.thread_id}[/dim]")
    if result.interrupted:
        console.print(
            f"[yellow]需要审批：uv run python -m app.scripts.graph_chat --approve "
            f"--thread {result.thread_id}[/yellow]"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LangGraph 工作流客服（带审批）")
    parser.add_argument("message", nargs="?", default="", help="单轮消息；不给则交互模式")
    parser.add_argument("--thread", default=None, help="会话 ID（默认新建）")
    parser.add_argument("--user", default="demo-user", help="用户标识（长期记忆按它隔离）")
    parser.add_argument("--approve", action="store_true", help="审批指定会话的挂起动作")
    parser.add_argument("--reject", action="store_true", help="拒绝指定会话的挂起动作")
    parser.add_argument("--json", action="store_true", help="单轮输出 JSON")
    parser.add_argument("--no-steps", action="store_true", help="不显示节点路径")
    parser.add_argument("--memories", action="store_true", help="列出当前用户的长期记忆")
    args = parser.parse_args()

    if args.memories:
        _print_memories(args.user)
        return 0

    if args.approve or args.reject:
        if not args.thread:
            parser.error("--approve/--reject 需要配合 --thread 使用")
        service = ChatService()
        try:
            result = service.resume(args.thread, decision="approve" if args.approve else "reject")
        except AppError as exc:
            console.print(f"[red]✗ {exc}[/red]")
            return 1
        _print_turn(result, show_steps=not args.no_steps)
        console.print(f"[dim]thread_id = {result.thread_id}[/dim]")
        return 0

    if args.message:
        return _run_once(args.message, thread_id=args.thread, as_json=args.json, user_id=args.user)
    return _run_interactive(args.thread, show_steps=not args.no_steps, user_id=args.user)


if __name__ == "__main__":
    sys.exit(main())
