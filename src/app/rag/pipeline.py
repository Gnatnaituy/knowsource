"""RAG 主流程：摄取（离线）与问答（在线）。

=== 两条链路 ===

    摄取: 文件 -> 解析(loader) -> 分块(splitter) -> 嵌入 -> 存 pgvector(store)
    问答: 问题 -> 嵌入 -> 向量检索 -> 拼上下文 -> LLM 生成 -> 带引用返回

这两个函数就是整个 M1 的"接口"。CLI、API 都只是它们的外壳——
所以以后要加混合检索、rerank、query 改写，只改这里，接口层不动。
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

from app.config import Settings, get_settings
from app.errors import ConfigurationError
from app.llm import get_chat_model
from app.rag.loader import load_corpus
from app.rag.models import AnswerResult, IngestReport, RetrievedChunk
from app.rag.prompts import build_messages, extract_citations, format_context
from app.rag.retriever import RetrievalTrace, retrieve_documents
from app.rag.splitter import split_documents
from app.rag.store import KnowledgeStore

logger = logging.getLogger(__name__)


# ======================================================================
# 摄取
# ======================================================================
def ingest_path(
    path: str | Path,
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    force: bool = False,
    base_dir: Path | None = None,
) -> IngestReport:
    """摄取一个文件或目录。

    - 默认增量：文件内容（sha256）没变就跳过；
    - 变了：先按 source 删掉旧块，再写新块（避免新旧政策同时命中）；
    - 单个文件报错不影响其他文件。
    """
    s = settings or get_settings()
    store = store or KnowledgeStore(s)

    corpus = load_corpus(path, base_dir=base_dir)
    errors = list(corpus.errors)

    grouped: dict[str, list[Document]] = defaultdict(list)
    for doc in corpus.documents:
        grouped[str(doc.metadata.get("source", ""))].append(doc)

    existing = store.existing_hashes()

    scanned = len(grouped) + len(errors)  # 尝试过的文件数（含失败）
    added = skipped = chunks_added = chunks_deleted = 0

    for source, docs in grouped.items():
        doc_hash = str(docs[0].metadata.get("doc_hash", ""))
        if not force and existing.get(source) == doc_hash:
            logger.info("跳过未变更文件: %s", source)
            skipped += 1
            continue

        try:
            deleted = store.delete_by_source(source)
            chunks = split_documents(docs, settings=s)
            written = store.add_documents(chunks)
        except Exception as exc:  # noqa: BLE001 - 单文件失败继续处理其他文件
            message = f"{source}: {exc}"
            logger.warning("摄取失败 -> %s", message)
            errors.append(message)
            continue

        added += 1
        chunks_deleted += deleted
        chunks_added += written
        logger.info("已摄取 %s：%d 块（删除旧块 %d）", source, written, deleted)

    return IngestReport(
        files_scanned=scanned,
        files_added=added,
        files_skipped=skipped,
        chunks_added=chunks_added,
        chunks_deleted=chunks_deleted,
        errors=errors,
    )


# ======================================================================
# 检索
# ======================================================================
def retrieve_with_trace(
    question: str,
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    mode: str | None = None,
    top_k: int | None = None,
) -> RetrievalTrace:
    """执行检索并返回全过程（向量/BM25/融合/重排各阶段的名次）。

    CLI 的 --explain 用它；排查"为什么答错"时，先看这个再改 prompt。
    """
    return retrieve_documents(question, settings=settings, store=store, mode=mode, top_k=top_k)


def retrieve(
    question: str,
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    mode: str | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """只做检索，不调 LLM。调试检索质量、M2 做评估都靠它。"""
    trace = retrieve_with_trace(question, settings=settings, store=store, mode=mode, top_k=top_k)
    return [_to_chunk(doc) for doc in trace.final_hits]


def _to_chunk(doc: Document) -> RetrievedChunk:
    metadata = doc.metadata
    score = metadata.get("_final_score")
    return RetrievedChunk(
        text=doc.page_content,
        source=str(metadata.get("source", "未知")),
        title=str(metadata.get("title", "未命名")),
        page=metadata.get("page"),  # type: ignore[arg-type]
        chunk_index=int(metadata.get("chunk_index", 0)),
        score=round(float(score), 4) if score is not None else None,
    )


# ======================================================================
# 问答
# ======================================================================
def answer(
    question: str,
    *,
    settings: Settings | None = None,
    store: KnowledgeStore | None = None,
    top_k: int | None = None,
    mode: str | None = None,
) -> AnswerResult:
    """RAG 问答：检索（可选 hybrid/rerank）-> 拼上下文 -> 生成 -> 抽引用。"""
    s = settings or get_settings()
    if not s.llm_configured():
        raise ConfigurationError(
            "生成答案需要 LLM，但当前没有配置 DEEPSEEK_API_KEY",
            hint="在 .env 填 Key；或把 LLM_PROVIDER=fake 先跑通链路（答案是假的）",
        )

    started = time.perf_counter()
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")

    trace = retrieve_with_trace(question, settings=s, store=store, mode=mode, top_k=top_k)
    contexts = [_to_chunk(doc) for doc in trace.final_hits]

    if not contexts:
        model_name = _model_name(s)
        return AnswerResult(
            question=question,
            answer="知识库里还没有检索到相关内容。请先摄取文档（make ingest），或换个问法。",
            contexts=[],
            cited=[],
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model_name,
        )

    documents = [
        Document(
            page_content=chunk.text,
            metadata={
                "source": chunk.source,
                "title": chunk.title,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
            },
        )
        for chunk in contexts
    ]
    context_text = format_context(documents, max_chars=s.rag_max_context_chars)
    messages = build_messages(question, context_text)

    model = get_chat_model(s, temperature=0)  # RAG 要稳定，温度设 0
    response = model.invoke(messages)
    answer_text = _message_text(response)

    return AnswerResult(
        question=question,
        answer=answer_text,
        contexts=contexts,
        cited=extract_citations(answer_text),
        latency_ms=int((time.perf_counter() - started) * 1000),
        model=_model_name(s),
    )


def _message_text(message: BaseMessage) -> str:
    """兼容 LangChain 1.x 的 content blocks 格式。

    1.x 起，部分 provider 的 `message.content` 可能是
    `[{"type": "text", "text": "..."}]` 这样的块列表，而不是纯字符串。
    这个小函数避免上层到处写类型判断。
    """
    content = message.content
    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []
    for block in content:  # type: ignore[union-attr]
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts).strip()


def _model_name(settings: Settings) -> str:
    if settings.llm_provider == "fake":
        return "fake-list-model"
    return settings.deepseek_model
