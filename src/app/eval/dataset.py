"""评估集加载与校验。

格式：每行一个 JSON 对象（JSONL），字段：

    id            唯一编号，如 q001
    question      问题
    answer        标准答案（供人工参考，不直接用于自动评分）
    sources       期望命中的文件（文件名即可，检索结果里是相对路径）
    must_have     回答中必须出现的关键事实（数字/名词），用于 keyword_coverage
    type          fact | table | multi_hop | absence（absence = 知识库没有答案）

为什么用 JSONL 而不是 CSV/Excel？
- 一行一条，diff 友好（改一条只变一行），适合 git 追踪评估集的演进；
- 字段可以嵌套（sources 是数组），不需要转义地狱。

校验很严格：字段缺失、id 重复、absence 却带了 sources，都会直接报错。
评估集是"度量衡"，度量衡本身错了，后面所有实验都没有意义。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

VALID_TYPES = {"fact", "table", "multi_hop", "absence"}
REQUIRED_FIELDS = {"id", "question", "answer", "sources", "must_have", "type"}


class EvalDatasetError(ValueError):
    """评估集格式错误。"""


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expected_answer: str
    sources: tuple[str, ...]
    must_have: tuple[str, ...]
    case_type: str

    @property
    def is_absence(self) -> bool:
        return self.case_type == "absence"


def load_cases(path: str | Path) -> list[EvalCase]:
    file_path = Path(path)
    if not file_path.exists():
        raise EvalDatasetError(f"评估集不存在: {file_path}")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):  # 允许注释行，方便标注实验说明
            continue

        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalDatasetError(f"第 {line_number} 行不是合法 JSON: {exc}") from exc

        missing = REQUIRED_FIELDS - set(raw)
        if missing:
            raise EvalDatasetError(f"第 {line_number} 行缺少字段: {sorted(missing)}")

        if raw["id"] in seen_ids:
            raise EvalDatasetError(f"第 {line_number} 行 id 重复: {raw['id']}")
        seen_ids.add(raw["id"])

        if raw["type"] not in VALID_TYPES:
            raise EvalDatasetError(f"第 {line_number} 行 type 非法: {raw['type']}")

        sources = tuple(raw["sources"])
        must_have = tuple(raw["must_have"])
        if raw["type"] == "absence":
            if sources or must_have:
                raise EvalDatasetError(
                    f"第 {line_number} 行是不可回答问题，不应该有 sources/must_have"
                )
        elif not sources:
            raise EvalDatasetError(f"第 {line_number} 行缺少期望来源 sources")

        cases.append(
            EvalCase(
                id=raw["id"],
                question=raw["question"],
                expected_answer=raw["answer"],
                sources=sources,
                must_have=must_have,
                case_type=raw["type"],
            )
        )

    if not cases:
        raise EvalDatasetError(f"评估集为空: {file_path}")
    return cases


def dataset_summary(cases: list[EvalCase]) -> dict[str, int]:
    """按题型统计，写在报告里，避免"题目分布变了导致指标不可比"。"""
    summary: dict[str, int] = {}
    for case in cases:
        summary[case.case_type] = summary.get(case.case_type, 0) + 1
    summary["total"] = len(cases)
    return summary
