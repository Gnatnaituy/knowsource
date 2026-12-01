"""分块与 prompt 拼装测试（离线）。"""

from __future__ import annotations

from langchain_core.documents import Document

from app.config import Settings
from app.rag.prompts import extract_citations, format_context
from app.rag.splitter import split_documents


def _settings(chunk_size: int = 200, overlap: int = 40) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="fake",
        embedding_provider="fake",
        rag_chunk_size=chunk_size,
        rag_chunk_overlap=overlap,
    )


def test_split_respects_chunk_size_and_indexes() -> None:
    text = "用户签收后七天内可以申请无理由退货。" * 60
    doc = Document(page_content=text, metadata={"source": "a.md", "title": "A"})

    chunks = split_documents([doc], settings=_settings(chunk_size=200, overlap=40))

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 200 for chunk in chunks)
    # chunk_index 必须按出现顺序连续，引用才可靠
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["source"] == "a.md" for chunk in chunks)
    assert all(chunk.metadata["title"] == "A" for chunk in chunks)


def test_split_drops_tiny_chunks() -> None:
    docs = [Document(page_content="  短  ", metadata={"source": "a.md"})]
    assert split_documents(docs, settings=_settings()) == []


def test_chunk_index_restarts_per_source() -> None:
    docs = [
        Document(page_content="甲" * 500, metadata={"source": "a.md"}),
        Document(page_content="乙" * 500, metadata={"source": "b.md"}),
    ]
    chunks = split_documents(docs, settings=_settings(chunk_size=120, overlap=0))

    a_indexes = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "a.md"]
    b_indexes = [c.metadata["chunk_index"] for c in chunks if c.metadata["source"] == "b.md"]
    assert a_indexes[0] == 0 and b_indexes[0] == 0


def test_format_context_numbering_and_location() -> None:
    docs = [
        Document(
            page_content="退款 3 个工作日到账。", metadata={"source": "退款.md", "chunk_index": 0}
        ),
        Document(
            page_content="保修 12 个月。",
            metadata={"source": "手册.pdf", "page": 2, "chunk_index": 1},
        ),
    ]

    context = format_context(docs)

    assert "[1]" in context and "[2]" in context
    assert "退款.md" in context
    assert "第 2 页" in context
    assert "第 2 段" in context  # chunk_index=1 -> 展示为"第 2 段"


def test_format_context_truncates_by_max_chars() -> None:
    docs = [
        Document(page_content="A" * 100, metadata={"source": "a.md", "chunk_index": 0}),
        Document(page_content="B" * 100, metadata={"source": "b.md", "chunk_index": 0}),
    ]
    # 只够放第一段，第二段应被丢弃（而不是把某段截成半句）
    context = format_context(docs, max_chars=150)
    assert "[1]" in context
    assert "[2]" not in context


def test_extract_citations_dedup_and_order() -> None:
    assert extract_citations("结论一[1]，结论二[3]，补充[1]。") == [1, 3]
    assert extract_citations("没有引用") == []
    assert extract_citations("[10] 超出范围也先抽出来，由上层校验") == [10]
