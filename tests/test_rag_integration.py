"""RAG 集成测试：需要真实的 Postgres（make db-up）。

用假 embedding + 假 LLM，因此不花任何 API 费用、结果确定。
它验证的是"链路与数据正确性"（写入/去重/删除/检索/引用），不是"回答质量"——
回答质量要靠 M2 的评估集，而不是单元测试。
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest

from app.config import Settings
from app.health import check_database
from app.rag.pipeline import answer, ingest_path, retrieve
from app.rag.store import KnowledgeStore

SAMPLE_KB = "data/fixtures/sample_kb"


@pytest.fixture(scope="module")
def env() -> Iterator[tuple[Settings, KnowledgeStore]]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="fake",
        embedding_provider="fake",
        langsmith_tracing=False,
        deepseek_api_key="",
        dashscope_api_key="",
        langsmith_api_key="",
        # 每次测试用独立 collection，避免污染开发数据
        rag_collection=f"test_{uuid.uuid4().hex[:10]}",
    )
    if not check_database(settings.database_url).ok:
        pytest.skip("Postgres 未启动，跳过集成测试（make db-up）")

    store = KnowledgeStore(settings)
    yield settings, store
    store.drop_collection()
    store.engine.dispose()


def test_ingest_and_incremental_skip(env: tuple[Settings, KnowledgeStore]) -> None:
    settings, store = env

    first = ingest_path(SAMPLE_KB, settings=settings, store=store)
    assert first.files_added == 7  # 6 个 md/txt + 1 个 PDF（3 页合并成同一个 source）
    assert first.chunks_added > 0
    assert first.chunks_deleted == 0
    assert first.ok

    # 第二次摄取：内容没变，应全部跳过（增量更新的核心行为）
    second = ingest_path(SAMPLE_KB, settings=settings, store=store)
    assert second.files_added == 0
    assert second.files_skipped == first.files_added
    assert store.count() == first.chunks_added


def test_force_reingest_replaces_chunks(env: tuple[Settings, KnowledgeStore]) -> None:
    settings, store = env
    before = store.count()

    report = ingest_path(SAMPLE_KB, settings=settings, store=store, force=True)

    # 先删后写：块数不膨胀，且确实发生过删除
    assert report.chunks_deleted > 0
    assert store.count() == before


def test_retrieve_returns_scored_chunks(env: tuple[Settings, KnowledgeStore]) -> None:
    settings, store = env
    hits = retrieve("退款几天到账", settings=settings, store=store, top_k=3)

    assert len(hits) == 3
    assert all(hit.score is not None for hit in hits)
    assert all(0.0 <= hit.score <= 1.0 for hit in hits if hit.score is not None)
    assert all(hit.text.strip() for hit in hits)


def test_hybrid_retrieval_uses_bm25(env: tuple[Settings, KnowledgeStore]) -> None:
    """混合检索：即使向量是假的，BM25 的字面匹配也能工作。"""
    from app.rag.pipeline import retrieve_with_trace

    settings, store = env
    trace = retrieve_with_trace(
        "退款几天到账", settings=settings, store=store, mode="hybrid", top_k=3
    )

    assert trace.mode == "hybrid"
    assert len(trace.final_hits) == 3
    assert trace.vector_hits, "向量召回不应为空"
    assert trace.bm25_hits, "BM25 对'退款'应该有命中"
    assert trace.fused_hits
    # 融合后的块必须带 RRF 分数
    assert all("_rrf_score" in doc.metadata for doc in trace.fused_hits)


def test_rerank_degrades_when_not_configured(env: tuple[Settings, KnowledgeStore]) -> None:
    """离线配置没有 DASHSCOPE_API_KEY：rerank 应该降级而不是报错。"""
    from app.rag.pipeline import retrieve_with_trace

    settings, store = env
    trace = retrieve_with_trace(
        "退款几天到账", settings=settings, store=store, mode="hybrid_rerank", top_k=3
    )

    assert trace.rerank_used is False
    assert any("rerank" in warning for warning in trace.warnings)
    assert len(trace.final_hits) == 3


def test_answer_offline_pipeline(env: tuple[Settings, KnowledgeStore]) -> None:
    settings, store = env
    result = answer("退款几天到账", settings=settings, store=store, top_k=3)

    assert result.answer  # 假模型也会返回文本
    assert len(result.contexts) == 3
    # 假模型不输出引用编号，因此引用列表为空、校验为真
    assert result.cited == []
    assert result.citation_valid
    assert result.model == "fake-list-model"
