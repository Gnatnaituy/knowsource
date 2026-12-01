"""M5 记忆效果评估：3 个场景，量化"记得住"对体验的影响。

用法：
    uv run python -m app.scripts.eval_memory
    uv run python -m app.scripts.eval_memory --json

三个场景（都走真实模型 + 真实 Postgres 记忆库）：
1. 画像召回：先说"常用订单号 A123"，新会话只问"我的订单到哪了"，
   期望不使用订单号也能查到 A123（记忆生效）。
2. 偏好遵循：先说"回答简短、不要表格"，新会话问退款政策，
   期望答案更短且不含 Markdown 表格。
3. 用户隔离：另一个用户问同样问题，期望**不会**用 A123（不能串号）。

每个场景用独立的临时 user_id，跑完自动清理记忆，不污染演示数据。
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from rich.console import Console
from rich.table import Table

from app.errors import AppError
from app.graph.service import ChatService
from app.memory.store import get_memory_store

console = Console()

PREFERENCE_ANSWER = "介绍一下退款政策，包括到账时间和运费规则。"


def _scenario_profile_recall(service: ChatService, user_id: str) -> dict:
    service.start("记住：我的常用订单号是 A123", user_id=user_id)
    result = service.start("我的订单到哪了", user_id=user_id)
    recalled = any(
        step.startswith("memory:load:") and not step.endswith(":0") for step in result.steps
    )
    used_order = "A123" in result.answer and ("发货" in result.answer or "顺丰" in result.answer)
    return {
        "name": "画像召回（记住订单号）",
        "pass": recalled and used_order,
        "detail": f"memory命中={recalled} 使用A123={used_order}",
        "answer": result.answer[:120],
    }


def _scenario_preference(service: ChatService, user_id: str) -> dict:
    service.start("记住：以后回答我尽量简短，不要用表格", user_id=user_id)
    result = service.start(PREFERENCE_ANSWER, user_id=user_id)
    short = len(result.answer) <= 500
    no_table = "|" not in result.answer
    return {
        "name": "偏好遵循（简短、无表格）",
        "pass": short and no_table,
        "detail": f"长度={len(result.answer)} 无表格={no_table}",
        "answer": result.answer[:120],
    }


def _scenario_isolation(service: ChatService, owner_id: str, other_id: str) -> dict:
    service.start("记住：我的常用订单号是 A123", user_id=owner_id)
    result = service.start("我的订单到哪了", user_id=other_id)
    # 注意：回答里出现"A123"当示例不算泄露；真正泄露是"查到了 A123 的物流"
    leaked = "A123" in result.answer and ("发货" in result.answer or "顺丰" in result.answer)
    return {
        "name": "用户隔离（不能串号）",
        "pass": not leaked,
        "detail": f"泄露A123={leaked}",
        "answer": result.answer[:120],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="记忆效果评估")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    memory = get_memory_store()
    runner_id = uuid.uuid4().hex[:8]
    owner = f"eval-owner-{runner_id}"
    other = f"eval-other-{runner_id}"

    try:
        service = ChatService()
        results = [
            _scenario_profile_recall(service, owner),
            _scenario_preference(service, owner),
            _scenario_isolation(service, owner, other),
        ]
    except AppError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        return 1
    finally:
        memory.clear(owner)
        memory.clear(other)

    passed = sum(1 for item in results if item["pass"])
    if args.json:
        payload = {"passed": passed, "total": len(results), "results": results}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    table = Table(
        title=f"记忆效果评估（{passed}/{len(results)} 通过）", header_style="bold magenta"
    )
    table.add_column("场景")
    table.add_column("结果", width=6)
    table.add_column("细节")
    table.add_column("回答摘要", overflow="fold")
    for item in results:
        table.add_row(
            item["name"],
            "[green]✓[/green]" if item["pass"] else "[red]✗[/red]",
            item["detail"],
            item["answer"].replace("\n", " "),
        )
    console.print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
