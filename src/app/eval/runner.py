"""评估执行器：跑单题、聚合指标、生成 LangSmith evaluator。

设计要点：
1. **评估和线上用同一套 `pipeline.answer`**，不复制一份"评估专用逻辑"——
   否则评估结果和线上行为会漂移，这是评估体系最常见的坑。
2. 单题失败不中断整轮（LLM 超时/限流很常见），记日志继续。
3. 指标聚合时跳过 None（不可回答问题没有检索指标），所以每项指标的样本数可能不同，
   报告里要写清 n，否则会误导。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.config import Settings
from app.eval.dataset import EvalCase
from app.eval.metrics import (
    case_passed,
    citation_score,
    keyword_coverage,
    refusal_score,
    retrieval_scores,
)
from app.rag.models import RetrievedChunk
from app.rag.pipeline import answer
from app.rag.store import KnowledgeStore

logger = logging.getLogger(__name__)

# 报告里固定展示的指标顺序
METRIC_KEYS = (
    "retrieval_hit",
    "retrieval_recall",
    "mrr",
    "keyword_coverage",
    "citation_ok",
    "refusal_ok",
    "pass",
)


@dataclass
class CaseResult:
    case: EvalCase
    answer: str
    contexts: list[RetrievedChunk]
    cited: list[int]
    citation_valid: bool
    latency_ms: int
    metrics: dict[str, float | None]

    @property
    def passed(self) -> bool:
        return self.metrics.get("pass") == 1.0


def evaluate_case(
    case: EvalCase,
    *,
    settings: Settings,
    store: KnowledgeStore,
    mode: str,
) -> CaseResult:
    """跑一题并计算全部指标。"""
    result = answer(case.question, settings=settings, store=store, mode=mode)
    retrieved_sources = [context.source for context in result.contexts]

    metrics: dict[str, float | None] = {}

    if case.is_absence:
        # 不可回答问题：只看是否明确拒答
        metrics.update({"retrieval_hit": None, "retrieval_recall": None, "mrr": None})
        metrics["keyword_coverage"] = None
        metrics["citation_ok"] = None
        metrics["refusal_ok"] = refusal_score(result.answer)
    else:
        metrics.update(retrieval_scores(retrieved_sources, case.sources))
        metrics["keyword_coverage"] = keyword_coverage(result.answer, case.must_have)
        metrics["citation_ok"] = citation_score(
            result.cited, len(result.contexts), result.citation_valid
        )
        metrics["refusal_ok"] = None

    metrics["pass"] = 1.0 if case_passed(metrics, case.case_type) else 0.0

    return CaseResult(
        case=case,
        answer=result.answer,
        contexts=result.contexts,
        cited=result.cited,
        citation_valid=result.citation_valid,
        latency_ms=result.latency_ms,
        metrics=metrics,
    )


def aggregate(rows: list[CaseResult]) -> dict[str, float | None]:
    """按指标求均值；None 表示该题不适用，不计入分母。"""
    summary: dict[str, float | None] = {"n": len(rows)}  # type: ignore[assignment]
    for key in METRIC_KEYS:
        values = [row.metrics.get(key) for row in rows if row.metrics.get(key) is not None]
        summary[key] = round(sum(values) / len(values), 4) if values else None  # type: ignore[arg-type]
    return summary


def aggregate_by_type(rows: list[CaseResult]) -> dict[str, dict[str, float | None]]:
    """按题型分组聚合。只看总分容易被某一类题掩盖问题。"""
    groups: dict[str, list[CaseResult]] = {}
    for row in rows:
        groups.setdefault(row.case.case_type, []).append(row)
    return {case_type: aggregate(group) for case_type, group in sorted(groups.items())}


def failed_cases(rows: list[CaseResult]) -> list[CaseResult]:
    return [row for row in rows if not row.passed]


# ======================================================================
# LangSmith 适配
# ======================================================================
def build_langsmith_evaluators() -> list[Callable[..., Any]]:
    """把本地指标函数包装成 LangSmith evaluator。

    evaluator 签名是 (run, example) -> dict；输入来自我们 target 的返回值，
    所以这里能拿到 contexts / cited / answer，再复用同一套纯函数重算指标。
    这样 UI 上的分数和本地报告来自同一份定义。
    """

    def _contexts(run: Any) -> list[str]:
        raw = (run.outputs or {}).get("contexts", [])
        return [item.get("source", "") if isinstance(item, dict) else str(item) for item in raw]

    def _expected(example: Any) -> list[str]:
        return (example.outputs or {}).get("sources", []) or []

    def retrieval_hit(run: Any, example: Any) -> dict[str, Any]:
        expected = _expected(example)
        if not expected:
            return {"key": "retrieval_hit", "score": None}
        return {
            "key": "retrieval_hit",
            "score": retrieval_scores(_contexts(run), expected)["retrieval_hit"],
        }

    def retrieval_recall(run: Any, example: Any) -> dict[str, Any]:
        expected = _expected(example)
        if not expected:
            return {"key": "retrieval_recall", "score": None}
        return {
            "key": "retrieval_recall",
            "score": retrieval_scores(_contexts(run), expected)["retrieval_recall"],
        }

    def mrr(run: Any, example: Any) -> dict[str, Any]:
        expected = _expected(example)
        if not expected:
            return {"key": "mrr", "score": None}
        return {"key": "mrr", "score": retrieval_scores(_contexts(run), expected)["mrr"]}

    def keyword(run: Any, example: Any) -> dict[str, Any]:
        must_have = (example.outputs or {}).get("must_have", []) or []
        answer_text = (run.outputs or {}).get("answer", "")
        return {"key": "keyword_coverage", "score": keyword_coverage(answer_text, must_have)}

    def citation(run: Any, example: Any) -> dict[str, Any]:
        outputs = run.outputs or {}
        expected = _expected(example)
        if not expected:
            return {"key": "citation_ok", "score": None}
        return {
            "key": "citation_ok",
            "score": citation_score(
                outputs.get("cited", []),
                len(outputs.get("contexts", [])),
                bool(outputs.get("citation_valid")),
            ),
        }

    def refusal(run: Any, example: Any) -> dict[str, Any]:
        case_type = (example.outputs or {}).get("type", "")
        if case_type != "absence":
            return {"key": "refusal_ok", "score": None}
        return {"key": "refusal_ok", "score": refusal_score((run.outputs or {}).get("answer", ""))}

    return [retrieval_hit, retrieval_recall, mrr, keyword, citation, refusal]
