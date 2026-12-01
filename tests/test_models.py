"""模型接入层测试：离线模式必须可用，缺 Key 必须给出可操作的错误。"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.embeddings import get_embeddings
from app.errors import ConfigurationError
from app.llm import get_chat_model
from app.rerank import get_reranker


def test_fake_chat_model_invoke(offline_settings: Settings) -> None:
    model = get_chat_model(offline_settings)
    msg = model.invoke("你好")
    assert msg.content
    assert "离线" in msg.content


def test_fake_embedding_dimension(offline_settings: Settings) -> None:
    vec = get_embeddings(offline_settings).embed_query("测试文本")
    assert len(vec) == offline_settings.qwen_embedding_dim
    # DeterministicFakeEmbedding 必须是确定性的，否则测试不可复现
    assert vec == get_embeddings(offline_settings).embed_query("测试文本")


def test_missing_deepseek_key_raises() -> None:
    s = Settings(_env_file=None, llm_provider="deepseek", deepseek_api_key="")  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError) as exc_info:
        get_chat_model(s)
    assert "DEEPSEEK_API_KEY" in str(exc_info.value)


def test_missing_dashscope_key_raises() -> None:
    s = Settings(_env_file=None, embedding_provider="dashscope", dashscope_api_key="")  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError):
        get_embeddings(s)


def test_reranker_degrades_to_none(offline_settings: Settings) -> None:
    # 没配 Key 时返回 None 而不是抛错：调用方据此跳过重排
    assert get_reranker(offline_settings) is None
