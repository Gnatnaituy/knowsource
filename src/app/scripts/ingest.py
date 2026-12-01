"""摄取 CLI。

用法：
    make ingest                                   # 摄取样例知识库（data/fixtures/sample_kb）
    uv run python -m app.scripts.ingest data/raw                # 摄取你自己的文档
    uv run python -m app.scripts.ingest data/raw --force        # 忽略哈希，强制重建
    uv run python -m app.scripts.ingest data/raw --offline      # 离线跑通链路（写入 kb_offline）

你会看到：每个文件的解析、分块数、是否跳过（增量），以及最终集合统计。
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

from app.config import Settings
from app.errors import AppError
from app.rag.pipeline import ingest_path
from app.rag.store import KnowledgeStore
from app.scripts._common import build_settings

console = Console()


def _print_header(settings: Settings, path: str, force: bool) -> None:
    console.print("[bold cyan]RAG 摄取[/bold cyan]")
    console.print(f"  路径        : {path}")
    console.print(f"  collection  : {settings.rag_collection}")
    embedding_model = (
        settings.qwen_embedding_model if settings.embedding_provider == "dashscope" else "fake"
    )
    console.print(
        f"  embedding   : {settings.embedding_provider} / {embedding_model} "
        f"({settings.qwen_embedding_dim} 维)"
    )
    console.print(
        f"  分块        : size={settings.rag_chunk_size} overlap={settings.rag_chunk_overlap}"
    )
    console.print(f"  强制重建    : {'是' if force else '否（内容未变则跳过）'}")
    if settings.embedding_provider == "fake":
        console.print(
            "[yellow]⚠ 离线模式：向量是确定性随机数，"
            "检索结果没有语义意义，仅用于验证链路。[/yellow]"
        )
    console.print()


def _print_report(report, store: KnowledgeStore) -> None:
    table = Table(title="摄取结果", show_header=True, header_style="bold magenta")
    table.add_column("指标")
    table.add_column("值", justify="right")
    table.add_row("扫描文件", str(report.files_scanned))
    table.add_row("新增/更新", f"[green]{report.files_added}[/green]")
    table.add_row("跳过（未变更）", str(report.files_skipped))
    table.add_row("删除旧块", str(report.chunks_deleted))
    table.add_row("写入新块", f"[green]{report.chunks_added}[/green]")
    console.print(table)

    if report.errors:
        console.print("\n[red]失败文件：[/red]")
        for error in report.errors:
            console.print(f"  [red]✗[/red] {error}")

    stats = store.stats()
    console.print(
        f"\n当前集合 [bold]{stats['collection']}[/bold]："
        f"{stats['chunks']} 块 / {stats['sources']} 个文件"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="把文档摄取进 pgvector 知识库")
    parser.add_argument("path", help="文件或目录路径，例如 data/fixtures/sample_kb")
    parser.add_argument("--force", action="store_true", help="忽略内容哈希，强制重建该文件的块")
    parser.add_argument("--offline", action="store_true", help="使用假模型/假向量，不需要 Key")
    parser.add_argument("--collection", default=None, help="覆盖 RAG_COLLECTION")
    args = parser.parse_args()

    settings = build_settings(offline=args.offline, collection=args.collection)
    _print_header(settings, args.path, args.force)

    try:
        store = KnowledgeStore(settings)
        report = ingest_path(args.path, settings=settings, store=store, force=args.force)
    except AppError as exc:
        console.print(f"[red]✗ {exc}[/red]")
        return 1
    except FileNotFoundError as exc:
        console.print(f"[red]✗ 路径不存在: {exc}[/red]")
        return 1

    _print_report(report, store)

    if report.ok:
        console.print("\n[green]✓ 完成[/green]。下一步：")
        console.print(
            f'  uv run python -m app.scripts.ask "退款几天到账"'
            f"{' --offline' if args.offline else ''}"
        )
        return 0

    console.print(f"\n[red]✗ 有 {len(report.errors)} 个文件失败（其余已成功）[/red]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
