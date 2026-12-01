"""文档解析测试（全部离线，不依赖任何外部服务）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.rag.loader import DocumentLoadError, load_corpus

REPO_ROOT = Path(__file__).resolve().parents[1]
PDF_FIXTURE = REPO_ROOT / "data/fixtures/sample_kb/产品-便携充电宝P2用户手册.pdf"


def test_markdown_metadata(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "退款政策.md").write_text("# 退款政策\n\n七天无理由退货。", encoding="utf-8")

    corpus = load_corpus(kb, base_dir=tmp_path)

    assert len(corpus.documents) == 1
    assert not corpus.errors
    doc = corpus.documents[0]
    assert doc.metadata["source"] == "kb/退款政策.md"  # 相对 base_dir，稳定可读
    assert doc.metadata["title"] == "退款政策"  # 取一级标题
    assert doc.metadata["page"] is None
    assert doc.metadata["file_suffix"] == ".md"
    assert len(doc.metadata["doc_hash"]) == 64
    assert doc.metadata["char_count"] == len(doc.page_content.strip())


def test_gb18030_fallback(tmp_path: Path) -> None:
    """中文文档常见 GBK/GB18030 编码，UTF-8 解不开时要自动回退。"""
    path = tmp_path / "gbk.txt"
    path.write_bytes("中文编码测试：七天无理由".encode("gb18030"))

    corpus = load_corpus(path, base_dir=tmp_path)

    assert "七天无理由" in corpus.documents[0].page_content


def test_directory_skips_unsupported_files(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "a.md").write_text("# A\n\n内容", encoding="utf-8")
    (kb / "b.docx").write_bytes(b"not supported yet")
    (kb / ".hidden.md").write_text("# 隐藏文件", encoding="utf-8")

    corpus = load_corpus(kb, base_dir=tmp_path)

    assert len(corpus.documents) == 1
    assert corpus.documents[0].metadata["source"] == "kb/a.md"


def test_unsupported_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "x.docx"
    path.write_bytes(b"x")
    with pytest.raises(DocumentLoadError):
        load_corpus(path, base_dir=tmp_path)


def test_empty_directory_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DocumentLoadError):
        load_corpus(empty, base_dir=tmp_path)


def test_pdf_pages_and_metadata() -> None:
    """PDF 一页一个 Document，page 从 1 开始（引用要精确到页）。"""
    corpus = load_corpus(PDF_FIXTURE, base_dir=REPO_ROOT)

    assert len(corpus.documents) == 3
    assert [doc.metadata["page"] for doc in corpus.documents] == [1, 2, 3]
    assert all(doc.metadata["source"].endswith(".pdf") for doc in corpus.documents)
    assert all(doc.page_content.strip() for doc in corpus.documents)
