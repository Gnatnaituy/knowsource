"""向量库封装：pgvector（Postgres）。

=== 为什么要包一层，而不是到处直接调 PGVector？ ===

1. PGVector 只提供"存/查"，但真实工程还需要：按 source 删除（增量更新）、统计、重建集合、
   按元数据过滤；这些要么自己写 SQL，要么组合 SDK，包一层才有统一入口。
2. 未来换库（Qdrant/Milvus）时，业务代码不用动——这就是"依赖倒置"的实际收益。
3. 学习价值：你会看到 LangChain 的向量库在数据库里**到底长什么样**。

=== LangChain 在 Postgres 里建的两张表 ===

    langchain_pg_collection  (uuid, name, cmetadata)        -- 一个 collection = 一套知识库
    langchain_pg_embedding   (id, collection_id, embedding vector(1024), document, cmetadata jsonb)

`cmetadata` 是 JSONB，所以可以直接用 SQL 按来源过滤：
    WHERE cmetadata->>'source' = 'data/fixtures/sample_kb/退款政策.md'

这也是选真数据库而不是内存向量库的价值：出问题能直接用 SQL 看数据。
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.config import Settings, get_settings
from app.embeddings import get_embeddings
from app.errors import AppError

logger = logging.getLogger(__name__)

_COLLECTION_TABLE = "langchain_pg_collection"
_EMBEDDING_TABLE = "langchain_pg_embedding"


class StoreError(AppError):
    """向量库访问失败（连不上、表结构不匹配、SQL 报错）。"""

    def __init__(self, message: str, *, hint: str = "", original: Exception | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.original = original

    def __str__(self) -> str:
        base = self.message
        if self.hint:
            base += f"\n修复建议: {self.hint}"
        return base


class KnowledgeStore:
    """一套知识库（一个 pgvector collection）的读写入口。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embeddings: Embeddings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embeddings or get_embeddings(self._settings)
        self._collection_name = self._settings.rag_collection

    # ------------------------------------------------------------------
    # 懒加载：让 API 在没有数据库时也能启动，只在真正用到时才报错
    # ------------------------------------------------------------------
    @cached_property
    def engine(self) -> Engine:
        return create_engine(
            self._settings.database_url,
            pool_pre_ping=True,  # 连接被数据库踢掉后自动重连，生产必备
            pool_size=5,
            max_overflow=5,
            future=True,
        )

    @cached_property
    def vectorstore(self) -> PGVector:
        """首次访问时连库、建表、建 collection，并校验向量维度。"""
        try:
            return PGVector(
                embeddings=self._embeddings,
                connection=self.engine,
                collection_name=self._collection_name,
                # 维度必须与 embedding 模型输出一致；
                # 换 embedding 模型时一定要换 collection 名或删表重建，否则会报维度不匹配。
                embedding_length=self._settings.qwen_embedding_dim,
                use_jsonb=True,
                pre_delete_collection=False,
            )
        except Exception as exc:  # noqa: BLE001
            raise StoreError(
                f"初始化向量库失败: {type(exc).__name__}: {exc}",
                hint="确认 `make db-up` 已启动，且 DATABASE_URL 指向 localhost:5434；"
                "如果换过 embedding 维度，需要换 RAG_COLLECTION 名或删表重建",
                original=exc,
            ) from exc

    # ------------------------------------------------------------------
    # 写
    # ------------------------------------------------------------------
    def add_documents(self, documents: list[Document]) -> int:
        """批量写入。PGVector 会自动调用 embeddings（内部按 chunk_size 分批请求）。"""
        if not documents:
            return 0
        try:
            ids = self.vectorstore.add_documents(documents)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"写入向量库失败: {exc}", original=exc) from exc
        return len(ids)

    def delete_by_source(self, source: str) -> int:
        """删除某个文件的全部块。增量更新的关键：先删旧块，再写新块。

        为什么必须删：同一个文件改了内容，旧块和新块会同时存在，
        检索时可能同时命中"旧政策"和"新政策"，这是 RAG 最常见的脏数据事故。
        """
        collection_id = self._collection_id()
        if collection_id is None:
            return 0

        statement = text(
            f"""
            DELETE FROM {_EMBEDDING_TABLE}
            WHERE collection_id = :collection_id
              AND cmetadata->>'source' = :source
            """
        )
        try:
            with self.engine.begin() as conn:
                result = conn.execute(statement, {"collection_id": collection_id, "source": source})
                return int(result.rowcount or 0)
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"按来源删除失败: {exc}", original=exc) from exc

    # ------------------------------------------------------------------
    # 读
    # ------------------------------------------------------------------
    def similarity_search(
        self,
        query: str,
        *,
        k: int | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """向量检索，返回 (片段, 相关度 0~1)。

        PGVector 的 `similarity_search_with_score` 返回的是**余弦距离**（越小越像），
        这里统一转换成"相关度 = 1 - 距离"并截断到 [0,1]，避免上层理解成本。
        """
        top_k = k or self._settings.rag_top_k
        try:
            hits = self.vectorstore.similarity_search_with_score(
                query,
                k=top_k,
                filter=metadata_filter,  # type: ignore[arg-type]
            )
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"检索失败: {exc}", original=exc) from exc

        return [(doc, max(0.0, min(1.0, 1.0 - float(distance)))) for doc, distance in hits]

    def count(self) -> int:
        collection_id = self._collection_id()
        if collection_id is None:
            return 0
        with self.engine.connect() as conn:
            row = conn.execute(
                text(
                    f"SELECT count(*) FROM {_EMBEDDING_TABLE} WHERE collection_id = :collection_id"
                ),
                {"collection_id": collection_id},
            ).first()
        return int(row[0]) if row else 0

    def existing_hashes(self) -> dict[str, str]:
        """返回 {source: doc_hash}，用于判断文件是否需要重新摄取。

        所有块都带同一个 doc_hash，所以按 source 分组取一个即可。
        """
        collection_id = self._collection_id()
        if collection_id is None:
            return {}

        statement = text(
            f"""
            SELECT cmetadata->>'source' AS source, max(cmetadata->>'doc_hash') AS doc_hash
            FROM {_EMBEDDING_TABLE}
            WHERE collection_id = :collection_id
            GROUP BY 1
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(statement, {"collection_id": collection_id}).mappings().all()
        return {row["source"]: row["doc_hash"] for row in rows if row["source"]}

    def stats(self) -> dict[str, Any]:
        """给 CLI / API 看的集合概况。"""
        return {
            "collection": self._collection_name,
            "chunks": self.count(),
            "sources": len(self.existing_hashes()),
            "embedding_provider": self._settings.embedding_provider,
            "embedding_model": self._settings.qwen_embedding_model
            if self._settings.embedding_provider == "dashscope"
            else "deterministic-fake",
            "embedding_dim": self._settings.qwen_embedding_dim,
            "chunk_size": self._settings.rag_chunk_size,
            "chunk_overlap": self._settings.rag_chunk_overlap,
            "top_k": self._settings.rag_top_k,
        }

    # ------------------------------------------------------------------
    # 维护
    # ------------------------------------------------------------------
    def drop_collection(self) -> None:
        """删掉整个 collection（实验时重建索引用）。"""
        try:
            self.vectorstore.delete_collection()
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"删除 collection 失败: {exc}", original=exc) from exc
        finally:
            # 清掉缓存，下次访问会重新建表/建 collection
            self.__dict__.pop("vectorstore", None)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _collection_id(self) -> str | None:
        """拿到 collection 的 uuid；表不存在说明还没摄取过任何文档，视为空。"""
        _ = self.vectorstore  # 确保表已创建（首次访问会建表）
        try:
            with self.engine.connect() as conn:
                row = conn.execute(
                    text(f"SELECT uuid FROM {_COLLECTION_TABLE} WHERE name = :name"),
                    {"name": self._collection_name},
                ).first()
        except Exception as exc:  # noqa: BLE001
            raise StoreError(f"查询 collection 失败: {exc}", original=exc) from exc
        return str(row[0]) if row else None
