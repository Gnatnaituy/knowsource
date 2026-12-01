"""问答 CLI（M2 版：支持三种检索策略 + 全过程解释）。

用法：
    make ask Q="退款几天到账"
    uv run python -m app.scripts.ask "退款几天到账" --mode vector
    uv run python -m app.scripts.ask "退款几天到账" --explain    # 看每一阶段的召回
    uv run python -m app.scripts.ask "充电宝保修多久" --retrieve  # 只检索不生成
    uv run python -m app.scripts.ask --stats

`--explain` 是 M2 最重要的学习工具：它把「向量召回 → BM25 召回 → RRF 融合 → rerank」
每一步的排名都打出来。回答错的时候，你能立刻判断问题出在哪一层，而不是瞎改 prompt。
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
from app.rag.pipeline import answer, retrieve, retrieve_with_trace
from app.rag.retriever import RetrievalTrace
from app.rag.store import KnowledgeStore
from app.scripts._common import build_settings

console = Console()

MODES = ("vector", "hybrid", "hybrid_rerank")


def _file_name(source: str) -> str:
    return source.rsplit("/", 1)[-1]


def _print_contexts(contexts: list[RetrievedChunk], *, show_text: bool, title: str) -> None:
    if not contexts:
        console.print("[yellow]没有检索到任何片段（知识库为空？先跑 make ingest）[/yellow]")
        return

    table = Table(title=title, show_header=True, header_style="bold magenta")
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
            _file_name(chunk.source),
            location,
            snippet,
        )
    console.print(table)


def _stage_table(title: str, docs: list, score_key: str, *, limit: int = 8) -> None:
    if not docs:
        return
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("名次", justify="right", width=4)
    table.add_column("文件", width=30, overflow="fold")
    table.add_column("页/段", justify="right", width=7)
    table.add_column("分数", justify="right", width=9)

    for rank, doc in enumerate(docs[:limit], start=1):
        metadata = doc.metadata
        score = metadata.get(score_key)
        location = f"{metadata.get('page') or '-'} / {int(metadata.get('chunk_index', 0)) + 1}"
        table.add_row(
            str(rank),
            _file_name(str(metadata.get("source", "未知"))),
            location,
            f"{score:.4f}" if isinstance(score, (int, float)) else "-",
        )
    console.print(table)


def _print_trace(trace: RetrievalTrace) -> None:
    console.print(Panel.fit(f"[bold]检索模式：{trace.mode}[/bold]", border_style="cyan"))
    for warning in trace.warnings:
        console.print(f"[yellow]⚠ {warning}[/yellow]")

    _stage_table("① 向量召回", trace.vector_hits, "_vector_score")
    _stage_table("② BM25 召回", trace.bm25_hits, "_bm25_score")
    _stage_table("③ RRF 融合", trace.fused_hits, "_rrf_score")
    if trace.rerank_used:
        _stage_table("④ rerank 重排", trace.reranked_hits, "_rerank_score")

    final_chunks = [
        RetrievedChunk(
            text=doc.page_content,
            source=str(doc.metadata.get("source", "未知")),
            title=str(doc.metadata.get("title", "未命名")),
            page=doc.metadata.get("page"),  # type: ignore[arg-type]
            chunk_index=int(doc.metadata.get("chunk_index", 0)),
            score=doc.metadata.get("_final_score"),
        )
        for doc in trace.final_hits
    ]
    _print_contexts(final_chunks, show_text=False, title="⑤ 最终送入 LLM 的片段")


def main() -> int:
    parser = argparse.ArgumentParser(description="基于知识库回答问题")
    parser.add_argument("question", nargs="?", default="", help="要问的问题")
    parser.add_argument("--top-k", type=int, default=None, help="最终片段数（默认取配置）")
    parser.add_argument(
        "--mode", choices=MODES, default=None, help="检索策略（默认取 .env 的 RAG_RETRIEVAL_MODE）"
    )
    parser.add_argument("--retrieve", action="store_true", help="只检索，不调用 LLM")
    parser.add_argument("--explain", action="store_true", help="打印检索每一阶段的名次")
    parser.add_argument("--show-context", action="store_true", help="打印完整片段文本")
    parser.add_argument("--stats", action="store_true", help="只看知识库统计")
    parser.add_argument("--offline", action="store_true", help="使用假模型/假向量，不需要 Key")
    parser.add_argument("--collection", default=None, help="覆盖 RAG_COLLECTION")
    args = parser.parse_args()

    settings: Settings = build_settings(offline=args.offline, collection=args.collection)
    mode = args.mode or settings.rag_retrieval_mode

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

        if args.retrieve or args.explain:
            trace = retrieve_with_trace(
                args.question, settings=settings, store=store, mode=mode, top_k=args.top_k
            )
            console.print(f"[bold]问题：[/bold]{args.question}\n")
            if args.explain:
                _print_trace(trace)
            else:
                chunks = retrieve(
                    args.question, settings=settings, store=store, mode=mode, top_k=args.top_k
                )
                _print_contexts(chunks, show_text=args.show_context, title="检索片段")
            return 0

        result = answer(args.question, settings=settings, store=store, top_k=args.top_k, mode=mode)
    except AppError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        return 1

    console.print(
        Panel(
            result.answer,
            title=f"[bold]回答[/bold]（{result.model} · {result.latency_ms} ms · {mode}）",
            border_style="green",
        )
    )

    console.print()
    _print_contexts(result.contexts, show_text=args.show_context, title="检索片段")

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
