"""M2 评估 CLI：用 50 题评估集量化三种检索策略。

用法：
    make eval                                  # 快速跑（默认 --limit 10，省时间省钱）
    uv run python -m app.scripts.eval          # 全量 50 题 × 3 种策略
    uv run python -m app.scripts.eval --mode hybrid_rerank --limit 5
    uv run python -m app.scripts.eval --push   # 全量跑完，推送到 LangSmith 生成实验
    uv run python -m app.scripts.eval --sync-only        # 只同步数据集
    uv run python -m app.scripts.eval --reset-dataset    # 删掉 LangSmith 数据集重建

=== 一次实验只改一个变量 ===

这是评估最重要的纪律。三个实验：
    vector        基线
    hybrid        在基线上只加 BM25 + RRF
    hybrid_rerank 在 hybrid 上只加 rerank
如果同时改 prompt 和检索，指标涨了也不知道是谁的功劳。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from app.config import Settings, get_settings
from app.eval.dataset import dataset_summary, load_cases
from app.eval.runner import (
    CaseResult,
    aggregate,
    build_langsmith_evaluators,
    evaluate_case,
    failed_cases,
)
from app.rag.store import KnowledgeStore

console = Console()

MODES = ("vector", "hybrid", "hybrid_rerank")


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _print_summary(cases, settings: Settings, modes: Sequence[str]) -> None:
    summary = dataset_summary(cases)
    parts = " / ".join(f"{k}={v}" for k, v in summary.items() if k != "total")
    embedding_model = (
        settings.qwen_embedding_model if settings.embedding_provider == "dashscope" else "fake"
    )
    console.print(
        f"[bold]评估集[/bold] {summary['total']} 题（{parts}）  "
        f"[bold]embedding[/bold]={settings.embedding_provider}/{embedding_model}  "
        f"[bold]top_k[/bold]={settings.rag_top_k} fetch_k={settings.rag_fetch_k}"
    )
    console.print(f"[bold]策略[/bold] {', '.join(modes)}\n")


def _print_comparison(reports: list[tuple[str, list[CaseResult], dict]]) -> None:
    table = Table(title="三种检索策略对比", show_header=True, header_style="bold magenta")
    table.add_column("模式")
    table.add_column("n", justify="right")
    table.add_column("命中", justify="right")
    table.add_column("召回", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("覆盖", justify="right")
    table.add_column("引用", justify="right")
    table.add_column("拒答", justify="right")
    table.add_column("通过", justify="right", style="bold green")
    table.add_column("ms", justify="right")

    for mode, rows, summary in reports:
        latencies = [row.latency_ms for row in rows]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        table.add_row(
            mode,
            str(summary["n"]),
            _fmt(summary["retrieval_hit"]),
            _fmt(summary["retrieval_recall"]),
            _fmt(summary["mrr"]),
            _fmt(summary["keyword_coverage"]),
            _fmt(summary["citation_ok"]),
            _fmt(summary["refusal_ok"]),
            _fmt(summary["pass"]),
            f"{avg_latency:.0f}",
        )
    console.print(table)

    # 相对基线（vector）的提升，比绝对值更有信息量
    baseline = next((s for m, _, s in reports if m == "vector"), None)
    if baseline and len(reports) > 1:
        delta = Table(title="相对基线（vector）的变化", show_header=True)
        delta.add_column("模式")
        names = {
            "retrieval_hit": "命中",
            "retrieval_recall": "召回",
            "mrr": "MRR",
            "keyword_coverage": "覆盖",
            "pass": "通过",
        }
        for key in names:
            delta.add_column(names[key], justify="right")
        for mode, _, summary in reports:
            if mode == "vector":
                continue
            cells = []
            for key in ("retrieval_hit", "retrieval_recall", "mrr", "keyword_coverage", "pass"):
                base, current = baseline[key], summary[key]
                if base is None or current is None:
                    cells.append("-")
                else:
                    change = current - base
                    sign = "+" if change >= 0 else ""
                    cells.append(f"{sign}{change:.3f}")
            delta.add_row(mode, *cells)
        console.print(delta)


def _print_failures(reports: list[tuple[str, list[CaseResult], dict]]) -> None:
    for mode, rows, _ in reports:
        failures = failed_cases(rows)
        if not failures:
            continue
        console.print(f"\n[red]{mode} 未通过 {len(failures)} 题[/red]（看答案错在哪）")
        for row in failures[:8]:
            metrics = row.metrics
            console.print(
                f"  [dim]{row.case.id}[/dim] [{row.case.case_type}] {row.case.question}\n"
                f"    关键词={_fmt(metrics.get('keyword_coverage'))} "
                f"引用={_fmt(metrics.get('citation_ok'))} "
                f"召回={_fmt(metrics.get('retrieval_recall'))} "
                f"拒答={_fmt(metrics.get('refusal_ok'))}\n"
                f"    回答: {row.answer[:100].replace(chr(10), ' ')}"
            )
        if len(failures) > 8:
            console.print(f"  …还有 {len(failures) - 8} 题未显示")


# ======================================================================
# LangSmith 同步与实验
# ======================================================================
def _make_client(settings: Settings):
    from langsmith import Client

    return Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        api_url=settings.langsmith_endpoint or None,
    )


def _sync_dataset(client, dataset_name: str, cases, *, reset: bool) -> int:
    from langsmith import schemas

    if reset:
        try:
            client.delete_dataset(dataset_name=dataset_name)
            console.print(f"[yellow]已删除旧数据集 {dataset_name}[/yellow]")
        except Exception:  # noqa: BLE001 - 不存在就算了
            pass

    try:
        client.read_dataset(dataset_name=dataset_name)
    except Exception:  # noqa: BLE001
        client.create_dataset(
            dataset_name=dataset_name,
            description=(
                "企业知识库 RAG 评估集：50 题，覆盖退款/发票/物流/产品/账户/差旅 + 不可回答"
            ),
        )
        console.print(f"[green]创建数据集 {dataset_name}[/green]")

    existing = {
        (example.inputs or {}).get("id")
        for example in client.list_examples(dataset_name=dataset_name)
    }
    pending = [
        schemas.ExampleCreate(
            inputs={"id": case.id, "question": case.question},
            reference_outputs={
                "answer": case.expected_answer,
                "sources": list(case.sources),
                "must_have": list(case.must_have),
                "type": case.case_type,
            },
            metadata={"case_type": case.case_type},
        )
        for case in cases
        if case.id not in existing
    ]
    if pending:
        client.create_examples(dataset_name=dataset_name, examples=pending)
    return len(pending)


def _push_experiments(
    client,
    dataset_name: str,
    reports: list[tuple[str, list[CaseResult], dict]],
    settings: Settings,
) -> list[str]:
    from langsmith import evaluate

    experiments: list[str] = []
    for mode, rows, _ in reports:
        cache = {row.case.id: row for row in rows}

        def target(inputs: dict, _cache=cache) -> dict:
            """只读缓存，不重复调 LLM——本地已经跑过了，避免花两遍钱。"""
            row = _cache[inputs["id"]]
            return {
                "answer": row.answer,
                "contexts": [
                    {"source": c.source, "page": c.page, "score": c.score} for c in row.contexts
                ],
                "cited": row.cited,
                "citation_valid": row.citation_valid,
            }

        results = evaluate(
            target,
            data=dataset_name,
            evaluators=build_langsmith_evaluators(),
            experiment_prefix=f"m2-{mode.replace('_', '-')}",
            metadata={
                "mode": mode,
                "top_k": settings.rag_top_k,
                "fetch_k": settings.rag_fetch_k,
                "chunk_size": settings.rag_chunk_size,
                "embedding": settings.qwen_embedding_model,
            },
            client=client,
            max_concurrency=8,
        )
        name = getattr(results, "experiment_name", None) or f"m2-{mode}"
        experiments.append(name)
        console.print(f"[green]✓ 已推送实验[/green] {name}（mode={mode}）")

    return experiments


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 评估：三种检索策略对比")
    parser.add_argument("--mode", choices=MODES, default=None, help="只跑一种策略（默认全跑）")
    parser.add_argument("--limit", type=int, default=10, help="只跑前 N 题（默认 10，0 表示全量）")
    parser.add_argument("--path", default=None, help="评估集路径（默认 data/eval/qa.jsonl）")
    parser.add_argument("--push", action="store_true", help="跑完推送到 LangSmith 生成实验")
    parser.add_argument("--sync-only", action="store_true", help="只同步数据集，不跑评估")
    parser.add_argument("--reset-dataset", action="store_true", help="同步前删除旧数据集")
    args = parser.parse_args()

    settings = get_settings()
    modes = (args.mode,) if args.mode else MODES
    cases = load_cases(args.path or settings.rag_eval_path)
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    _print_summary(cases, settings, modes)

    if args.sync_only:
        if not settings.langsmith_api_key.get_secret_value().strip():
            console.print("[red]缺少 LANGSMITH_API_KEY[/red]")
            return 1
        client = _make_client(settings)
        added = _sync_dataset(client, settings.rag_eval_dataset, cases, reset=args.reset_dataset)
        console.print(
            f"[green]✓ 数据集 {settings.rag_eval_dataset} 同步完成[/green]，新增 {added} 条"
        )
        return 0

    if not settings.llm_configured():
        console.print("[red]评估需要真实 LLM（LLM_PROVIDER=deepseek + Key）[/red]")
        return 1

    store = KnowledgeStore(settings)
    reports: list[tuple[str, list[CaseResult], dict]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("评估中", total=len(cases) * len(modes))
        for mode in modes:
            rows: list[CaseResult] = []
            for case in cases:
                try:
                    rows.append(evaluate_case(case, settings=settings, store=store, mode=mode))
                except Exception as exc:  # noqa: BLE001 - 单题失败不中断整轮
                    progress.console.print(
                        f"[red]✗ {case.id} 评估失败: {type(exc).__name__}: {exc}[/red]"
                    )
                progress.advance(task)
            reports.append((mode, rows, aggregate(rows)))

    console.print()
    _print_comparison(reports)
    _print_failures(reports)

    if args.push:
        if args.limit and args.limit > 0 and args.limit < len(load_cases(settings.rag_eval_path)):
            console.print(
                "[red]推送实验需要全量跑（--limit 0），否则数据集和实验结果数量对不上[/red]"
            )
            return 1
        if not settings.langsmith_api_key.get_secret_value().strip():
            console.print("[red]缺少 LANGSMITH_API_KEY，无法推送[/red]")
            return 1
        client = _make_client(settings)
        added = _sync_dataset(client, settings.rag_eval_dataset, cases, reset=args.reset_dataset)
        console.print(f"[dim]数据集同步：新增 {added} 条[/dim]")
        experiments = _push_experiments(client, settings.rag_eval_dataset, reports, settings)
        console.print("\n[bold]去 LangSmith 的 Datasets & Experiments 页面查看：[/bold]")
        for name in experiments:
            console.print(f"  - {name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
