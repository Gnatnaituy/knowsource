"""集中配置：所有环境变量的唯一入口。

三条工程原则（后面每个模块都会遵守）：
1. 业务代码禁止直接读 os.environ，只依赖 get_settings()——这样配置是"可测试"的，
   测试里把 Settings 对象传进去就行，不用到处 monkeypatch。
2. 密钥用 pydantic 的 SecretStr 包一层：日志、异常栈、repr 里只会出现 **********，
   避免"Key 泄漏进日志"这种真实事故。
3. 提供"是否可用"的判断方法（llm_configured 等），让程序能在缺 Key 时优雅降级，
   而不是启动即崩——这正是本项目"离线模式"能跑通的原因。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import ROOT_DIR


def mask_secret(value: str | SecretStr) -> str:
    """把密钥打码成 `sk-a****9f2c` 的形式，用于日志和 /health。

    少于 12 个字符的密钥一律全打码，因为短密钥打码后约等于明文。
    """
    raw = value.get_secret_value() if isinstance(value, SecretStr) else value
    raw = (raw or "").strip()
    if not raw:
        return ""
    if len(raw) < 12:
        return "****"
    return f"{raw[:4]}****{raw[-4:]}"


class Settings(BaseSettings):
    """应用配置。字段名小写，对应 .env 里的大写变量（大小写不敏感）。"""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------- 运行时 ----------
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # ---------- 模型提供方 ----------
    # fake = 离线模式：用 LangChain 自带的假模型跑通链路，不需要任何 API Key。
    llm_provider: Literal["deepseek", "fake"] = "deepseek"
    embedding_provider: Literal["dashscope", "fake"] = "dashscope"

    # ---------- DeepSeek（LLM） ----------
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    # ---------- 阿里云百炼 DashScope（Embedding / Rerank） ----------
    dashscope_api_key: SecretStr = SecretStr("")
    # OpenAI 兼容模式：embedding 直接复用 OpenAIEmbeddings
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # 原生模式：rerank 走这里（没有 OpenAI 兼容接口）
    dashscope_native_base_url: str = "https://dashscope.aliyuncs.com/api/v1"
    qwen_embedding_model: str = "text-embedding-v4"
    qwen_embedding_dim: int = Field(default=1024, gt=0)
    qwen_rerank_model: str = "gte-rerank-v2"

    # ---------- LangSmith（可观测性） ----------
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "knowsource-dev"
    langsmith_endpoint: str = ""

    # ---------- 数据库：Postgres + pgvector ----------
    # 用 SQLAlchemy 风格的 URL，langchain-postgres 直接吃这个格式
    database_url: str = "postgresql+psycopg://ai:ai@localhost:5434/ai_demo"

    # ---------- RAG 参数 ----------
    # 这些值都放进配置而不是硬编码，因为 M2 要拿它们做对照实验（一次只改一个）
    rag_collection: str = "kb_default"  # pgvector 里的 collection 名，可多套知识库并存
    rag_chunk_size: int = Field(default=800, gt=0)
    rag_chunk_overlap: int = Field(default=120, ge=0)
    rag_top_k: int = Field(default=5, gt=0)  # 最终给 LLM 看几个片段
    rag_fetch_k: int = Field(default=20, gt=0)  # 召回候选数（M2 rerank 用）
    rag_max_context_chars: int = Field(default=8000, gt=0)  # 拼给 LLM 的上下文上限

    # ---------- 检索策略（M2） ----------
    # vector        只用向量召回（基线）
    # hybrid        向量 + BM25 -> RRF 融合
    # hybrid_rerank 混合召回 -> cross-encoder 重排（默认，质量最好但多一次 API 调用）
    rag_retrieval_mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    rag_rrf_k: int = Field(default=60, gt=0)  # RRF 平滑常数，业界常用 60
    rag_vector_weight: float = Field(default=1.0, ge=0)  # 融合时向量召回的权重
    rag_bm25_weight: float = Field(default=1.0, ge=0)  # 融合时 BM25 的权重

    # ---------- 评估（M2） ----------
    rag_eval_path: str = "data/eval/qa.jsonl"
    rag_eval_dataset: str = "kb-eval-50"

    # ---------- API 安全（M6） ----------
    # 设为非空后，/v1/* 写接口要求请求头 X-API-Key 匹配（学习用的轻量鉴权）
    api_access_key: SecretStr = SecretStr("")

    # ---------- 记忆（M5） ----------
    # postgres = LangGraph PostgresStore（跨会话持久化）；memory = 进程内（测试用）
    memory_backend: Literal["postgres", "memory"] = "postgres"
    memory_top_k: int = Field(default=5, gt=0)  # 每轮注入多少条长期记忆
    memory_compact_after: int = Field(default=20, gt=2)  # 消息数超过多少触发压缩
    memory_keep_recent: int = Field(default=6, ge=1)  # 压缩后保留最近几条

    # ==================================================================
    # 能力可用性判断：这些方法决定了系统在"没配 Key"时的行为
    # ==================================================================

    def llm_configured(self) -> bool:
        if self.llm_provider == "fake":
            return True
        return bool(self.deepseek_api_key.get_secret_value().strip())

    def embedding_configured(self) -> bool:
        if self.embedding_provider == "fake":
            return True
        return bool(self.dashscope_api_key.get_secret_value().strip())

    def rerank_configured(self) -> bool:
        """rerank 没有 fake 实现：没 Key 时检索链路会跳过重排（优雅降级）。"""
        return bool(self.dashscope_api_key.get_secret_value().strip())

    def langsmith_configured(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key.get_secret_value().strip())

    def snapshot(self) -> dict[str, Any]:
        """/health 和冒烟脚本共用的配置快照——永不含明文密钥。"""
        return {
            "app_env": self.app_env,
            "llm": {
                "provider": self.llm_provider,
                "model": self.deepseek_model if self.llm_provider == "deepseek" else "fake-list",
                "configured": self.llm_configured(),
                "api_key": mask_secret(self.deepseek_api_key),
            },
            "embedding": {
                "provider": self.embedding_provider,
                "model": self.qwen_embedding_model
                if self.embedding_provider == "dashscope"
                else "deterministic-fake",
                "dim": self.qwen_embedding_dim,
                "configured": self.embedding_configured(),
                "api_key": mask_secret(self.dashscope_api_key),
            },
            "rerank": {
                "model": self.qwen_rerank_model,
                "configured": self.rerank_configured(),
            },
            "langsmith": {
                "tracing": self.langsmith_tracing,
                "project": self.langsmith_project,
                "configured": self.langsmith_configured(),
                "api_key": mask_secret(self.langsmith_api_key),
            },
            "database": {"url": _safe_db_url(self.database_url)},
            "api": {"auth_enabled": bool(self.api_access_key.get_secret_value().strip())},
            "memory": {
                "backend": self.memory_backend,
                "top_k": self.memory_top_k,
                "compact_after": self.memory_compact_after,
                "keep_recent": self.memory_keep_recent,
            },
            "rag": {
                "collection": self.rag_collection,
                "chunk_size": self.rag_chunk_size,
                "chunk_overlap": self.rag_chunk_overlap,
                "top_k": self.rag_top_k,
                "fetch_k": self.rag_fetch_k,
                "retrieval_mode": self.rag_retrieval_mode,
                "rrf_k": self.rag_rrf_k,
            },
        }


def _safe_db_url(url: str) -> str:
    """数据库 URL 里可能带密码，打码后再展示。"""
    if "@" not in url:
        return url
    head, tail = url.rsplit("@", 1)
    if "://" in head:
        scheme, _, _cred = head.partition("://")
        return f"{scheme}://****@{tail}"
    return f"****@{tail}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级单例。

    生产环境里配置在启动后基本不变，缓存可以减少重复解析 .env 的开销；
    测试里如果改了环境变量，记得调用 get_settings.cache_clear()。
    """
    return Settings()
