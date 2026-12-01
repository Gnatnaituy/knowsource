"""配置层测试：重点验证"不会泄漏密钥"和"缺 Key 时能优雅判断"。"""

from __future__ import annotations

import json

from app.config import Settings, mask_secret


def test_mask_secret_long() -> None:
    assert mask_secret("sk-1234567890abcdef") == "sk-1****cdef"


def test_mask_secret_empty_and_short() -> None:
    assert mask_secret("") == ""
    assert mask_secret("short") == "****"


def test_settings_defaults(offline_settings: Settings) -> None:
    assert offline_settings.llm_configured() is True  # fake 模式视为"可用"
    assert offline_settings.embedding_configured() is True
    # rerank 没有 fake 实现：没 Key 就是不可用，调用方要降级
    assert offline_settings.rerank_configured() is False
    assert offline_settings.langsmith_configured() is False


def test_configured_flags_require_real_key() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="deepseek",
        embedding_provider="dashscope",
        deepseek_api_key="sk-aaaaaaaaaaaaaaaa",
        dashscope_api_key="sk-bbbbbbbbbbbbbbbb",
    )
    assert s.llm_configured() is True
    assert s.embedding_configured() is True
    assert s.rerank_configured() is True


def test_snapshot_never_leaks_secret() -> None:
    secret = "sk-very-secret-value-1234567890"
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        llm_provider="deepseek",
        deepseek_api_key=secret,
        dashscope_api_key=secret,
        langsmith_api_key=secret,
    )
    dumped = json.dumps(s.snapshot(), ensure_ascii=False)
    assert secret not in dumped
    assert "****" in dumped


def test_snapshot_masks_database_password() -> None:
    s = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+psycopg://user:topsecret@db:5432/x",
    )
    assert "topsecret" not in json.dumps(s.snapshot())
    assert "db:5432/x" in json.dumps(s.snapshot())
