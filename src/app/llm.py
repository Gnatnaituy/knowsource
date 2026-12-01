"""LLM 工厂：把"用哪个模型"收敛到一个地方。

=== 为什么值得单独一层？ ===

真实项目一定会遇到这些事：
- 早期用 DeepSeek 省钱，上线前想换 Qwen/GPT 做对比；
- 单测和 CI 不能真的调 API；
- 某个场景需要 temperature=0（SQL 生成、抽取），另一个场景需要 0.7（写文案）。

如果这些 `ChatDeepSeek(...)` 构造散落在 20 个文件里，换模型就是灾难。
所以：**业务代码只调用 get_chat_model()，永远不直接 new 具体模型类。**

=== DeepSeek 的接入方式 ===

DeepSeek 提供 OpenAI 兼容协议，所以有两种写法：
1. `from langchain_deepseek import ChatDeepSeek` —— 官方集成，自动读 DEEPSEEK_API_KEY，
   并且额外解析了 DeepSeek 特有的 prompt cache 命中字段（省钱统计要用）；
2. `ChatOpenAI(base_url="https://api.deepseek.com", ...)` —— 通用写法。

我们用 1，但在注释里保留 2 的等价写法，方便你以后接其他 OpenAI 兼容服务（vLLM/Ollama/中转站）。
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings, get_settings
from app.errors import ConfigurationError

# 离线模式下的假回答。FakeListChatModel 按顺序取，取完会抛错，
# 所以这里给足数量，并且内容刻意模仿真实助手的口吻，方便调试 UI。
_FAKE_RESPONSES = [
    "（离线假模型）这是一条本地生成的回答，用来验证链路是否打通，不消耗任何 token。",
    "（离线假模型）我收到了你的问题。真实模式下这里会是 DeepSeek 的回答。",
    "（离线假模型）当前 LLM_PROVIDER=fake，请把 .env 里的 Key 填上再切回 deepseek。",
    "（离线假模型）这是一个用于测试流式输出的分块回答。",
    "（离线假模型）链路正常。",
]


def get_chat_model(
    settings: Settings | None = None,
    *,
    temperature: float | None = None,
    streaming: bool = False,
) -> BaseChatModel:
    """返回一个可用的聊天模型。

    Args:
        settings: 显式传入配置（测试用）；默认读全局单例。
        temperature: 覆盖默认温度。抽取/SQL 类任务建议 0，创作类建议 0.7。
        streaming: 是否开启流式。LangGraph 的 token 级流式依赖它。
    """
    s = settings or get_settings()

    if s.llm_provider == "fake":
        # FakeListChatModel 也实现了完整的 BaseChatModel 接口，
        # 因此 create_agent / 工具绑定之外的大部分链路都能用它跑通。
        return FakeListChatModel(responses=_FAKE_RESPONSES)

    if not s.llm_configured():
        raise ConfigurationError(
            "LLM_PROVIDER=deepseek 但没有配置 DEEPSEEK_API_KEY",
            hint="在 .env 里填 DEEPSEEK_API_KEY=sk-xxx；或临时改为 LLM_PROVIDER=fake 离线跑通链路",
        )

    # 延迟导入：离线模式下没必要加载 openai 客户端，也能加快 CLI 启动
    from langchain_deepseek import ChatDeepSeek

    return ChatDeepSeek(
        model=s.deepseek_model,
        api_key=s.deepseek_api_key.get_secret_value(),
        api_base=s.deepseek_base_url,  # 结尾是否带 /v1 都可以，SDK 会拼
        temperature=s.deepseek_temperature if temperature is None else temperature,
        max_retries=2,  # 网络抖动自动重试两次
        timeout=60,  # 单次请求超时，避免长任务卡死
        streaming=streaming,
    )
