"""测试公共 fixture。

原则：单元测试默认**离线**。
- 不依赖任何 API Key（用 LLM_PROVIDER=fake / EMBEDDING_PROVIDER=fake）；
- 不依赖数据库（需要 DB 的测试统一用 skip 标记）；
- 构造 Settings 时传 `_env_file=None` + 显式字段，避免被本地 .env 影响，
  这样在 CI 和同事机器上结果一致。
"""

from __future__ import annotations

import pytest

from app.config import Settings


@pytest.fixture
def offline_settings() -> Settings:
    """完全离线的配置：假模型 + 假向量。"""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env="test",
        llm_provider="fake",
        embedding_provider="fake",
        langsmith_tracing=False,
        deepseek_api_key="",
        dashscope_api_key="",
    )
