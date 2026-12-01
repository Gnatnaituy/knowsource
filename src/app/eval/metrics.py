"""评估指标：全部是纯函数，不依赖 LLM、不依赖 LangSmith。

为什么要纯函数？
- 本地跑和 LangSmith evaluator 用同一套计算，避免"两个地方口径不一致"；
- 可以单元测试（见 tests/test_eval_metrics.py）；
- 指标定义必须可解释——如果说不清一个指标怎么算，就不该用它做决策。

=== 本项目的指标 ===

检索层（不需要 LLM，便宜、快）：
- retrieval_hit：top_k 里是否至少有一个片段来自期望文件；
- retrieval_recall：期望文件被召回的比例（多文档问题才有意义）；
- mrr：第一个正确片段的名次倒数（越靠前越好，衡量排序质量）。

生成层：
- keyword_coverage：标准答案里的关键事实，在回答中出现了多少（0~1）；
- citation_ok：回答是否给出有效引用（有编号且不越界）；
- refusal_ok：不可回答问题，回答是否明确拒答（防幻觉）。

这些是"可自动化的代理指标"，不是完美指标：
比如 keyword_coverage 无法判断结论是否正确，只能判断关键事实有没有出现。
真正的质量还要靠 LLM-as-judge 和人工抽检（M4/M6 做）。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# 回答中出现这些词，视为"明确拒答/表示资料不足"
REFUSAL_MARKERS = (
    "无法确定",
    "无法回答",
    "无法提供",
    "没有找到",
    "没有提及",
    "没有提到",
    "没有相关",
    "未提及",
    "未提供",
    "不包含",
    "资料中没有",
    "知识库中没有",
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """归一化文本，用于关键词匹配。

    处理三类差异：
    1. 空白：中文回答里"7 个自然日"和"7个自然日"应该视为相同；
    2. 波浪号/连字符：文档写"3~7 个工作日"，模型可能写"3-7 个工作日"；
    3. 大小写：英文型号如 USB-C。
    """
    text = text.lower()
    for source_char in ("～", "－", "—", "−"):
        text = text.replace(source_char, "-")
    text = text.replace("~", "-")
    return _WHITESPACE_RE.sub("", text)


def keyword_coverage(answer: str, must_have: Sequence[str]) -> float | None:
    """关键事实覆盖率：must_have 里有多少在回答中出现。

    这是比"答案和标准答案的字符串相似度"更实用的指标：
    同一个意思可以有无数种表述，但关键数字/名词通常是固定的。
    """
    if not must_have:
        return None
    normalized_answer = normalize(answer)
    hit = sum(1 for keyword in must_have if normalize(keyword) in normalized_answer)
    return hit / len(must_have)


def _source_matches(retrieved: str, expected: str) -> bool:
    """比较来源。检索结果里是完整相对路径，评估集里写文件名即可。"""
    return retrieved.endswith(expected) or expected.endswith(retrieved)


def retrieval_scores(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
) -> dict[str, float | None]:
    """检索层指标。expected_sources 为空（不可回答问题）时全部返回 None。"""
    if not expected_sources:
        return {"retrieval_hit": None, "retrieval_recall": None, "mrr": None}

    matched = [
        any(_source_matches(source, expected) for source in retrieved_sources)
        for expected in expected_sources
    ]
    recall = sum(matched) / len(expected_sources)

    mrr = 0.0
    for rank, source in enumerate(retrieved_sources, start=1):
        if any(_source_matches(source, expected) for expected in expected_sources):
            mrr = 1.0 / rank
            break

    return {
        "retrieval_hit": 1.0 if recall > 0 else 0.0,
        "retrieval_recall": recall,
        "mrr": mrr,
    }


def citation_score(cited: Sequence[int], n_contexts: int, citation_valid: bool) -> float | None:
    """引用是否有效：至少引用了一个片段，且编号不越界。

    注意它**不能**证明引用内容支持结论（那是语义判断），只证明格式合法。
    M4 会加 LLM 引用校验，届时这个指标会升级成"引用正确率"。
    """
    if n_contexts == 0:
        return None
    return 1.0 if (citation_valid and len(cited) > 0) else 0.0


def refusal_score(answer: str) -> float:
    """不可回答问题：明确拒答得 1 分，编造答案得 0 分。"""
    normalized = normalize(answer)
    return 1.0 if any(normalize(marker) in normalized for marker in REFUSAL_MARKERS) else 0.0


def case_passed(metrics: dict[str, float | None], case_type: str) -> bool:
    """单题是否"通过"：用于算 pass_rate，规则要写清楚，不能含糊。

    - 不可回答问题：必须明确拒答；
    - 其他问题：关键事实全覆盖 + 引用有效。
    """
    if case_type == "absence":
        return metrics.get("refusal_ok") == 1.0

    coverage = metrics.get("keyword_coverage")
    citation = metrics.get("citation_ok")
    return coverage == 1.0 and citation == 1.0
