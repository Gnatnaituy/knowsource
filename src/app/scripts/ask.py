"""问答 CLI（M1 版：纯向量检索 + 单轮回答）。

用法：
    make ask Q="退款几天到账"
    uv run python -m app.scripts.ask "退款几天到账" --retrieve   # 只看检索，不调 LLM
    uv run python -m app.scripts.ask --stats                     # 看集合概况
    uv run python -m app.scripts.ask "问题" --show-context       # 打印完整片段

`--retrieve` 是学习检索最常用的模式：不花 token，就能看到"召回了什么、排序对不对"。
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.config import Settings
from app.errors import AppError
from app.rag.models import RetrievedChunk
from app.rag.pipeline import answer, retrieve
from app.rag.store import KnowledgeStore
from app.scripts._common import build_settings

console = Console()


def _print_contexts(contexts: list[RetrievedChunk], *, show_text: bool) -> None:
    if not contexts:
        console.print("[yellow]没有检索到任何片段（知识库为空？先跑 make ingest）[/yellow]")
        return

    table = Table(title="检索片段", show_header=True, header_style="bold magenta")
    table.add_column("#", justify="right", width=2)
    table.add_column("相关度", justify="right", width=7)
    table.add_column("文件", width=26, overflow="fold")
    table.add_column("页/段", justify="right", width=7)
    table.add_column("内容（截断）", overflow="fold")

    for index, chunk in enumerate(contexts, start=1):
        location = f"{chunk.page or '-'} / {chunk.chunk_index + 1}"
        snippet = chunk.text if show_text else chunk.text[:70].replace("\n", " ") + "…"
        table.add_row(
            str(index),
            f"{chunk.score:.3f}" if chunk.score is not None else "-",
            chunk.source.rsplit("/", 1)[-1],  # 只显示文件名，完整路径在 API 响应里
            location,
            snippet,
        )
    console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="基于知识库回答问题")
    parser.add_argument("question", nargs="?", default="", help="要问的问题")
    parser.add_argument("--top-k", type=int, default=None, help="检索片段数（默认取配置）")
    parser.add_argument("--retrieve", action="store_true", help="只检索，不调用 LLM")
    parser.add_argument("--show-context", action="store_true", help="打印完整片段文本")
    parser.add_argument("--stats", action="store_true", help="只看知识库统计")
    parser.add_argument("--offline", action="store_true", help="使用假模型/假向量，不需要 Key")
    parser.add_argument("--collection", default=None, help="覆盖 RAG_COLLECTION")
    args = parser.parse_args()

    settings: Settings = build_settings(offline=args.offline, collection=args.collection)

    try:
        store = KnowledgeStore(settings)

        if args.stats:
            stats = store.stats()
            console.print(Panel.fit("[bold]知识库状态[/bold]", border_style="cyan"))
            for key, value in stats.items():
                console.print(f"  {key:20s} : {value}")
            return 0

        if not args.question.strip():
            parser.error('请提供问题，例如：uv run python -m app.scripts.ask "退款几天到账"')

        if args.retrieve:
            contexts = retrieve(args.question, settings=settings, store=store, top_k=args.top_k)
            console.print(f"[bold]问题：[/bold]{args.question}\n")
            _print_contexts(contexts, show_text=args.show_context)
            return 0

        result = answer(args.question, settings=settings, store=store, top_k=args.top_k)
    except AppError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        return 1

    console.print(
        Panel(
            result.answer,
            title=f"[bold]回答[/bold]（{result.model} · {result.latency_ms} ms）",
            border_style="green",
        )
    )

    console.print()
    _print_contexts(result.contexts, show_text=args.show_context)

    if result.contexts:
        if not result.cited:
            console.print(
                "[yellow]提示：答案没有标注引用编号。离线 fake 模型不会引用；"
                "真实模型若也这样，需要在 prompt 上加强约束。[/yellow]"
            )
        elif not result.citation_valid:
            console.print(
                f"[red]⚠ 模型引用了不存在的编号 {result.cited}"
                f"（共 {len(result.contexts)} 条资料）——这就是为什么要做引用校验。[/red]"
            )
        else:
            console.print(f"[green]✓ 引用编号有效：{result.cited}[/green]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
