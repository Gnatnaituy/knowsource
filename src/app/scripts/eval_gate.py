"""离线评估门禁：CI 用，不连数据库、不调 LLM/Embedding。

=== 为什么需要门禁 ===

单元测试能保证"代码没坏"，但保证不了"检索质量没退化"：
改分块参数、改分词逻辑、改停用词，测试全绿但召回率可能掉一半。
门禁用**固定语料 + 固定评估集 + 确定性 BM25** 计算检索指标，低于阈值就让 CI 失败。

=== 为什么只用 BM25 ===

CI 环境没有数据库、没有 API Key、也不该花 token。BM25 是纯本地计算：
把 fixtures 里的文档按生产同样的分块规则切好，建内存索引，直接算
retrieval_hit / retrieval_recall / MRR。它测的是"分词 + 分块 + 语料"这条链路，
恰好是 M2 里最容易改坏的部分。

阈值放在常量里（也可用环境变量覆盖），调整阈值必须在 PR 里说明原因。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from rich.console import Console
from rich.table import Table

from app.config import Settings, get_settings
from app.eval.dataset import load_cases
from app.eval.metrics import retrieval_scores
from app.rag.bm25 import BM25Index
from app.rag.loader import load_corpus
from app.rag.splitter import split_documents

console = Console()

SAMPLE_KB = "data/fixtures/sample_kb"

# 基线（2026-12 实测），留出少量余量以免环境差异导致抖动
THRESHOLDS = {
    "retrieval_hit": 0.90,
    "retrieval_recall": 0.90,
    "mrr": 0.85,
}


def _threshold(name: str) -> float:
    return float(os.getenv(f"GATE_{name.upper()}", THRESHOLDS[name]))


def run_gate(settings: Settings | None = None, *, top_k: int = 5) -> dict:
    s = settings or get_settings()
    corpus = load_corpus(SAMPLE_KB)
    chunks = split_documents(corpus.documents, settings=s)
    index = BM25Index(chunks)

    cases = [case for case in load_cases(s.rag_eval_path) if case.sources]
    rows: list[dict[str, float | None]] = []
    for case in cases:
        hits = index.search(case.question, k=top_k)
        sources = [doc.metadata.get("source", "") for doc, _, _ in hits]
        rows.append(retrieval_scores(sources, case.sources))

    aggregate: dict[str, float | None] = {}
    for key in ("retrieval_hit", "retrieval_recall", "mrr"):
        values = [row[key] for row in rows if row[key] is not None]
        aggregate[key] = round(sum(values) / len(values), 4) if values else None

    failures = [
        key
        for key in THRESHOLDS
        if aggregate.get(key) is None or aggregate[key] < _threshold(key)  # type: ignore[operator]
    ]
    return {"cases": len(cases), "metrics": aggregate, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description="离线检索质量门禁")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    result = run_gate(top_k=args.top_k)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["failures"] else 0

    table = Table(title=f"离线检索门禁（{result['cases']} 题，BM25）", header_style="bold magenta")
    table.add_column("指标")
    table.add_column("实测", justify="right")
    table.add_column("阈值", justify="right")
    table.add_column("结果", width=6)
    for key in THRESHOLDS:
        value = result["metrics"].get(key)
        ok = value is not None and value >= _threshold(key)
        table.add_row(
            key,
            f"{value:.4f}" if value is not None else "-",
            f"{_threshold(key):.2f}",
            "[green]✓[/green]" if ok else "[red]✗[/red]",
        )
    console.print(table)

    if result["failures"]:
        console.print(f"[red]门禁失败：{', '.join(result['failures'])}[/red]")
        return 1
    console.print("[green]✓ 门禁通过[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
