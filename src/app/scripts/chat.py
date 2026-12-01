"""多轮对话 CLI（M3 版：带工具调用的 Agent）。

用法：
    make chat                                   # 交互式多轮
    make chat Q="订单 A123 到哪了"               # 单轮
    uv run python -m app.scripts.chat "充电宝保修多久？" --show-tools
    uv run python -m app.scripts.chat "订单 A123 到哪了" --json   # 输出结构化结果

交互命令：
    /exit       退出
    /reset      清空对话历史
    /tools      查看可用工具及其参数
    /history    查看当前对话历史摘要

=== 为什么把"工具调用"打印出来 ===

学习 Agent 时，最危险的是"只看最终回答"：
回答对了可能是模型碰巧知道，回答错了可能是工具返回错数据。
把 工具名/参数/结果 打出来，你才能判断：
- 该调工具时调了吗？（工具选择）
- 参数对吗？（schema 设计）
- 工具返回什么？（数据质量）
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.agent.assistant import (
    AgentTurn,
    ToolCallRecord,
    build_agent,
    describe_tools,
    run_turn,
)
from app.agent.tools import build_tools
from app.config import get_settings
from app.errors import AppError
from app.messages import truncate

console = Console()

WELCOME = """[bold cyan]星海商城智能客服（M3 · Agent）[/bold cyan]
可以问知识库问题、查订单、创建工单。输入 [bold]/help[/bold] 查看命令，[bold]/exit[/bold] 退出。"""


def _print_tool_calls(records: list[ToolCallRecord]) -> None:
    if not records:
        console.print("[dim]（本轮未调用工具）[/dim]")
        return

    table = Table(title="工具调用", show_header=True, header_style="bold magenta")
    table.add_column("#", justify="right", width=2)
    table.add_column("工具", width=22)
    table.add_column("参数", overflow="fold")
    table.add_column("状态", width=8)
    table.add_column("返回（截断）", overflow="fold")

    for index, record in enumerate(records, start=1):
        status_style = "green" if record.status == "success" else "red"
        table.add_row(
            str(index),
            record.name,
            truncate(json.dumps(record.arguments, ensure_ascii=False), 60),
            f"[{status_style}]{record.status}[/{status_style}]",
            truncate(record.result, 90),
        )
    console.print(table)


def _print_turn(turn: AgentTurn, *, show_tools: bool) -> None:
    if show_tools:
        _print_tool_calls(turn.tool_calls)
    console.print(
        Panel(
            turn.answer,
            title=f"[bold]回答[/bold]（{turn.latency_ms} ms · {len(turn.tool_calls)} 次工具调用）",
            border_style="green",
        )
    )


def _handle_command(command: str, history: list, tools_info: list[dict[str, str]]) -> str:
    """返回 "continue" / "exit" / "reset"。"""
    command = command.strip().lower()
    if command in ("/exit", "/quit", "exit", "quit"):
        return "exit"
    if command == "/reset":
        history.clear()
        console.print("[yellow]对话历史已清空[/yellow]")
        return "continue"
    if command == "/tools":
        table = Table(title="可用工具", header_style="bold magenta")
        table.add_column("工具名", width=24)
        table.add_column("参数", width=24)
        table.add_column("用途")
        for info in tools_info:
            table.add_row(info["name"], info["params"], info["description"])
        console.print(table)
        return "continue"
    if command == "/history":
        console.print(f"[dim]当前历史 {len(history)} 条消息[/dim]")
        for message in history[-6:]:
            console.print(f"  - {type(message).__name__}: {truncate(str(message.content), 60)}")
        return "continue"
    if command == "/help":
        console.print("命令：/tools 工具列表 · /history 历史 · /reset 清空 · /exit 退出")
        return "continue"
    console.print(f"[yellow]未知命令 {command}，输入 /help 查看[/yellow]")
    return "continue"


def _run_interactive(*, show_tools: bool) -> int:
    settings = get_settings()
    try:
        tools = build_tools(settings=settings)
        agent = build_agent(settings=settings, tools=tools)
    except AppError as exc:
        console.print(f"[red]✗ 初始化失败：{exc}[/red]")
        return 1

    tools_info = describe_tools(tools)
    console.print(WELCOME)
    console.print(f"[dim]工具：{', '.join(info['name'] for info in tools_info)}[/dim]\n")

    history: list = []
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"

    while True:
        try:
            user_input = console.input("[bold blue]你 > [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]再见[/dim]")
            return 0

        if not user_input:
            continue
        if user_input.startswith("/"):
            if _handle_command(user_input, history, tools_info) == "exit":
                console.print("[dim]再见[/dim]")
                return 0
            continue

        try:
            turn = run_turn(agent, history, user_input=user_input, thread_id=thread_id)
        except AppError as exc:
            console.print(f"[red]✗ {exc}[/red]")
            continue
        except Exception as exc:  # noqa: BLE001 - 交互式 CLI 不应该因为一次失败退出
            console.print(f"[red]✗ {type(exc).__name__}: {exc}[/red]")
            continue

        _print_turn(turn, show_tools=show_tools)
        # 把本轮新增消息并入历史（包含工具调用与工具结果），多轮才有上下文
        history.extend(turn.new_messages)
        console.print()


def _run_once(user_input: str, *, show_tools: bool, as_json: bool) -> int:
    settings = get_settings()
    try:
        agent = build_agent(settings=settings)
        turn = run_turn(agent, [], user_input=user_input)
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
                    "answer": turn.answer,
                    "tool_calls": [
                        {
                            "name": record.name,
                            "arguments": record.arguments,
                            "status": record.status,
                            "result": record.result,
                        }
                        for record in turn.tool_calls
                    ],
                    "latency_ms": turn.latency_ms,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        _print_turn(turn, show_tools=show_tools)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="带工具的智能客服 Agent（多轮 CLI）")
    parser.add_argument("question", nargs="?", default="", help="单轮问题；不给则进入交互模式")
    parser.add_argument(
        "--show-tools", action="store_true", help="始终显示工具调用详情（交互模式默认显示）"
    )
    parser.add_argument("--json", action="store_true", help="单轮模式输出 JSON（便于脚本/测试）")
    args = parser.parse_args()

    if args.question:
        return _run_once(args.question, show_tools=True, as_json=args.json)
    return _run_interactive(show_tools=not args.json or args.show_tools)


if __name__ == "__main__":
    sys.exit(main())
