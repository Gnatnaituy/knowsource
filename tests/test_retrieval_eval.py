"""M2 检索与评估组件的纯函数测试（全部离线）。

这些测试的价值：指标定义一旦写错，后面所有实验结论都是错的。
所以指标函数必须被"钉死"在测试里。
"""

from __future__ import annotations

from langchain_core.documents import Document

from app.eval.metrics import (
    case_passed,
    citation_score,
    keyword_coverage,
    normalize,
    refusal_score,
    retrieval_scores,
)
from app.rag.bm25 import BM25Index, tokenize
from app.rag.fusion import doc_key, rrf_fuse


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def test_normalize_handles_whitespace_and_tilde() -> None:
    assert normalize("7 个自然日") == normalize("7个自然日")
    assert normalize("3~7 个工作日") == normalize("3-7 个工作日")


def test_keyword_coverage() -> None:
    assert keyword_coverage("退款将在 3 个工作日内到账", ["3 个工作日"]) == 1.0
    assert keyword_coverage("退款将在 3个工作日内到账", ["3 个工作日"]) == 1.0
    assert keyword_coverage("退款很快到账", ["3 个工作日"]) == 0.0
    assert keyword_coverage("包含 A 和 B", ["A", "B"]) == 1.0
    assert keyword_coverage("只包含 A", ["A", "B"]) == 0.5
    assert keyword_coverage("x", []) is None


def test_retrieval_scores_hit_recall_mrr() -> None:
    scores = retrieval_scores(
        ["data/kb/退款.md", "data/kb/物流.md"],
        ["退款.md"],
    )
    assert scores["retrieval_hit"] == 1.0
    assert scores["retrieval_recall"] == 1.0
    assert scores["mrr"] == 1.0  # 第一个就是正确来源


def test_retrieval_scores_rank_and_recall() -> None:
    scores = retrieval_scores(
        ["物流.md", "退款.md", "发票.md"],
        ["退款.md", "发票.md"],
    )
    assert scores["retrieval_hit"] == 1.0
    assert scores["retrieval_recall"] == 1.0
    assert scores["mrr"] == 0.5  # 正确来源排在第 2


def test_retrieval_scores_miss_and_absence() -> None:
    assert retrieval_scores(["无关.md"], ["退款.md"])["retrieval_hit"] == 0.0
    assert retrieval_scores(["无关.md"], ["退款.md"])["retrieval_recall"] == 0.0
    # 不可回答问题：不适用
    assert retrieval_scores(["x.md"], []) == {
        "retrieval_hit": None,
        "retrieval_recall": None,
        "mrr": None,
    }


def test_citation_and_refusal() -> None:
    assert citation_score([1, 2], 3, True) == 1.0
    assert citation_score([], 3, True) == 0.0
    assert citation_score([5], 3, False) == 0.0
    assert citation_score([], 0, True) is None

    assert refusal_score("根据现有资料无法确定。") == 1.0
    assert refusal_score("知识库中没有提到该信息") == 1.0
    assert refusal_score("年会在 12 月 20 日举办") == 0.0


def test_case_passed_rules() -> None:
    answerable = {"keyword_coverage": 1.0, "citation_ok": 1.0}
    assert case_passed(answerable, "fact") is True
    assert case_passed({"keyword_coverage": 0.5, "citation_ok": 1.0}, "fact") is False
    assert case_passed({"keyword_coverage": 1.0, "citation_ok": 0.0}, "fact") is False
    assert case_passed({"refusal_ok": 1.0}, "absence") is True
    assert case_passed({"refusal_ok": 0.0}, "absence") is False


# ----------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------
def _doc(text: str, source: str, index: int = 0) -> Document:
    return Document(
        page_content=text,
        metadata={"source": source, "chunk_index": index, "chunk_id": f"{source}#{index}"},
    )


def test_tokenize_filters_stopwords_and_punctuation() -> None:
    tokens = tokenize("我的退款，是在 3 个工作日内到账的。")
    assert "退款" in tokens
    assert "3" in tokens
    assert "的" not in tokens
    assert "，" not in tokens


def test_bm25_ranks_relevant_document() -> None:
    index = BM25Index(
        [
            _doc("用户签收后七天内可以申请无理由退款，退款三个工作日到账。", "退款.md"),
            _doc("顺丰特快运费 18 元一单，江浙沪次日达。", "物流.md"),
            _doc("增值税专用发票需要提供税号和开户行账号。", "发票.md"),
        ]
    )
    hits = index.search("退款几天到账", k=3)
    assert hits, "BM25 应该有命中"
    assert hits[0][0].metadata["source"] == "退款.md"
    assert hits[0][1] == 1  # 名次从 1 开始


def test_bm25_empty_query_or_corpus() -> None:
    index = BM25Index([_doc("退款政策", "退款.md")])
    assert index.search("", k=3) == []
    assert BM25Index([]).search("退款", k=3) == []


# ----------------------------------------------------------------------
# RRF
# ----------------------------------------------------------------------
def test_rrf_prefers_document_in_both_lists() -> None:
    a = _doc("A", "a.md")
    b = _doc("B", "b.md")
    c = _doc("C", "c.md")

    fused = rrf_fuse([[b, a], [a, c]], k=60)
    # A 在两路都出现，应该排第一
    assert doc_key(fused[0][0]) == doc_key(a)
    assert fused[0][1] > fused[1][1]


def test_rrf_dedupes_by_chunk_id() -> None:
    # 两路返回的是"同一个块"的不同对象，必须被识别为同一个
    doc1 = _doc("同样的内容", "a.md", 0)
    doc2 = _doc("同样的内容", "a.md", 0)
    fused = rrf_fuse([[doc1], [doc2]], k=60)
    assert len(fused) == 1


def test_rrf_weights() -> None:
    a = _doc("A", "a.md")
    b = _doc("B", "b.md")
    # 给第二路 0 权重，则第一路的结果占主导
    fused = rrf_fuse([[a], [b]], k=60, weights=[1.0, 0.0])
    assert [doc_key(doc) for doc, _ in fused] == [doc_key(a)]
