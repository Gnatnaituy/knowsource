"""脚本层公共工具。

`--offline` 标志的意义：
没有 API Key 时，用假模型 + 假向量把链路跑通。但**假向量是随机数，检索结果没有意义**，
所以离线模式默认写进单独的 collection（kb_offline），避免污染真实知识库——
这个细节是真实项目里"测试数据隔离"的最小版本。
"""

from __future__ import annotations

from app.config import Settings, get_settings

OFFLINE_COLLECTION = "kb_offline"


def build_settings(*, offline: bool = False, collection: str | None = None) -> Settings:
    updates: dict[str, object] = {}
    if offline:
        updates["llm_provider"] = "fake"
        updates["embedding_provider"] = "fake"
        updates["rag_collection"] = OFFLINE_COLLECTION
    if collection:
        updates["rag_collection"] = collection
    if not updates:
        return get_settings()
    return get_settings().model_copy(update=updates)
