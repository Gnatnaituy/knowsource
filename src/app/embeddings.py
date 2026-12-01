"""Embedding 工厂：Qwen text-embedding-v4（阿里云百炼）。

=== 关键知识点：DashScope 的两种接入模式 ===

1. **OpenAI 兼容模式**（本文件使用）
   https://dashscope.aliyuncs.com/compatible-mode/v1
   好处：可以直接用 langchain_openai 的 OpenAIEmbeddings，代码零适配，
   以后换成 OpenAI/硅基流动/vLLM 只改 base_url 和 model。
   坏处：只覆盖 chat 和 embeddings，rerank 等私有能力没有。

2. **原生模式**
   https://dashscope.aliyuncs.com/api/v1/services/...
   好处：能力最全（rerank、多模态、语音）。
   坏处：每个接口要自己适配（见 app/rerank.py）。

=== 一个必须知道的坑 ===

OpenAIEmbeddings 默认会先把文本用 tiktoken 编码成 token id 数组再发送
（为了做"超长文本自动切分"）。但 OpenAI 兼容的第三方服务大多只接受**原始字符串**，
收到 token 数组会报 "input must be string"。
所以这里必须设置 `check_embedding_ctx_length=False`，强制发送原始文本。
这是接入国产模型最高频的坑之一。
"""

from __future__ import annotations

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from app.config import Settings, get_settings
from app.errors import ConfigurationError


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    """返回 Embedding 实现。

    选择 fake 时返回确定性假向量：同样的文本永远得到同样的向量，
    适合在没有 Key 的情况下跑通 M1 的摄取/检索链路和单元测试。
    """
    s = settings or get_settings()

    if s.embedding_provider == "fake":
        return DeterministicFakeEmbedding(size=s.qwen_embedding_dim)

    if not s.embedding_configured():
        raise ConfigurationError(
            "EMBEDDING_PROVIDER=dashscope 但没有配置 DASHSCOPE_API_KEY",
            hint="在 .env 里填 DASHSCOPE_API_KEY=sk-xxx；或改为 EMBEDDING_PROVIDER=fake",
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=s.qwen_embedding_model,
        api_key=s.dashscope_api_key.get_secret_value(),
        base_url=s.dashscope_base_url,
        dimensions=s.qwen_embedding_dim,
        # 见模块 docstring：OpenAI 兼容服务不接受 token id 数组
        check_embedding_ctx_length=False,
        # DashScope 单次批大小有上限（v4 一般 10 条/批），设置 chunk_size 让 SDK 自动分批
        chunk_size=10,
        max_retries=2,
        request_timeout=60,
    )
