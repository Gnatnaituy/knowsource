"""文档解析：把各种格式变成 `Document`（文本 + 元数据）。

=== M1 最重要的一件事 ===

很多人以为 RAG 的效果由"模型/prompt"决定，实际上**一半以上的质量在解析和分块阶段就决定了**：
- PDF 解析出乱码 → 后面再好的模型也救不回来；
- 分块把一个政策切成两半 → 检索命中前半段，答案缺条件；
- 元数据没保留页码 → 用户无法核对，引用变成摆设。

所以这一层的产出不只是"文本"，而是**带完整溯源信息的文本**：
source（文件）、title、page（页码）、doc_hash（用于增量更新）、chunk_index（分块后加）。

=== 支持的格式 ===

- `.txt` / `.md` / `.markdown`：直接读（UTF-8 失败自动回退 GB18030，中文文档常见编码）
- `.pdf`：pypdf 按页解析，一页一个 Document（这样引用能精确到页）

Word/Excel/网页放到 M2 之后再加（需要专门的解析库，且坑更多）。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.documents import Document

from app import ROOT_DIR
from app.errors import AppError

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}

# 单个文件上限，防止误把视频/数据集目录拖进来
_MAX_FILE_BYTES = 20 * 1024 * 1024


class DocumentLoadError(AppError):
    """文件无法读取/解析。可预期错误，调用方可以选择跳过并继续。"""

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message}\n修复建议: {self.hint}" if self.hint else self.message


@dataclass
class LoadedCorpus:
    documents: list[Document] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # 单个文件的失败原因，不中断整体

    def __bool__(self) -> bool:
        return bool(self.documents)


def file_sha256(path: Path) -> str:
    """文件内容哈希：增量摄取时用它判断"这个文件改没改过"。"""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_corpus(path: str | Path, *, base_dir: Path | None = None) -> LoadedCorpus:
    """加载一个文件或整个目录。

    Args:
        path: 文件或目录。
        base_dir: 计算 `source` 相对路径的基准目录，默认仓库根目录。
            source 会写进向量库元数据，最后展示在引用里，所以要稳定、可读。
    """
    target = Path(path).expanduser().resolve()
    base = Path(base_dir or ROOT_DIR).resolve()

    if not target.exists():
        raise DocumentLoadError(
            f"路径不存在: {target}",
            hint="检查路径拼写；样例数据在 data/fixtures/sample_kb",
        )

    if target.is_file():
        # 单文件是"用户明确指定的"，解析失败应该直接报错；
        # 目录批量导入才允许"跳过坏文件继续"。
        return LoadedCorpus(documents=_load_file(target, base))

    # 目录分支：递归收集支持的格式，跳过隐藏文件
    files = sorted(
        p
        for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".")
    )

    corpus = LoadedCorpus()
    if not files:
        raise DocumentLoadError(
            f"目录里没有可解析的文件（支持 {', '.join(sorted(SUPPORTED_SUFFIXES))}）",
            hint=f"路径: {target}",
        )

    for file_path in files:
        try:
            corpus.documents.extend(_load_file(file_path, base))
        except Exception as exc:  # noqa: BLE001 - 单个文件失败不应中断批量导入
            message = f"{_display_path(file_path, base)}: {exc}"
            logger.warning("跳过无法解析的文件 -> %s", message)
            corpus.errors.append(message)

    return corpus


# ----------------------------------------------------------------------
# 各格式解析
# ----------------------------------------------------------------------
def _load_file(path: Path, base: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentLoadError(f"不支持的格式 {suffix}")

    size = path.stat().st_size
    if size > _MAX_FILE_BYTES:
        raise DocumentLoadError(f"文件过大（{size / 1024 / 1024:.1f} MB > 20 MB）")

    doc_hash = file_sha256(path)
    ingested_at = datetime.now(UTC).isoformat(timespec="seconds")

    if suffix == ".pdf":
        return _load_pdf(path, base, doc_hash, ingested_at)
    return _load_text(path, base, doc_hash, ingested_at)


def _load_text(path: Path, base: Path, doc_hash: str, ingested_at: str) -> list[Document]:
    raw = path.read_bytes()
    text = _decode(raw)
    text = _clean_text(text)
    if not text:
        raise DocumentLoadError("文件为空或全是空白字符")

    return [
        Document(
            page_content=text,
            metadata={
                **_base_metadata(path, base, doc_hash, ingested_at),
                "title": _guess_title(text, path),
                "page": None,
                "char_count": len(text),
            },
        )
    ]


def _load_pdf(path: Path, base: Path, doc_hash: str, ingested_at: str) -> list[Document]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise DocumentLoadError(f"PDF 打开失败: {exc}") from exc

    pdf_title = ""
    try:
        pdf_title = (reader.metadata or {}).get("/Title", "") or ""
    except Exception:  # noqa: BLE001 - 元数据损坏很常见，忽略即可
        pdf_title = ""

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - 单页解析失败不影响其他页
            logger.warning("%s 第 %d 页解析失败: %s", path.name, page_number, exc)
            continue
        text = _clean_text(text)
        if len(text) < 10:  # 空白页/纯图片页
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    **_base_metadata(path, base, doc_hash, ingested_at),
                    "title": pdf_title.strip() or path.stem,
                    "page": page_number,
                    "char_count": len(text),
                },
            )
        )

    if not documents:
        raise DocumentLoadError("PDF 没有可提取的文本（可能是扫描件，需要 OCR）")
    return documents


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
def _base_metadata(path: Path, base: Path, doc_hash: str, ingested_at: str) -> dict:
    return {
        "source": _display_path(path, base),
        "doc_hash": doc_hash,
        "ingested_at": ingested_at,
        "file_suffix": path.suffix.lower(),
    }


def _display_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base).as_posix()
    except ValueError:
        return path.name  # 文件不在 base 下时退化为文件名


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # 把 3 个以上连续空行压成 1 个空行：PDF 解析经常产生大量空行
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _guess_title(text: str, path: Path) -> str:
    """Markdown 取第一个一级标题；否则用文件名。"""
    for line in text.split("\n")[:40]:
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()[:120]
    return path.stem[:120]
