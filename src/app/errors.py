"""业务异常与配置异常.

为什么要单独定义异常？
- 配置错误（缺 Key、模型名写错）属于"启动期错误"，应该在启动时就炸掉并给出修复提示，
  而不是等用户问第三个问题时才抛一个 KeyError。
- 把"可预期的错误"和"真正的 bug"分开，API 层才能决定返回 400 还是 500。
"""

from __future__ import annotations


class AppError(Exception):
    """所有业务异常的基类。"""


class ConfigurationError(AppError):
    """配置缺失或非法。message 面向用户，hint 给出修复动作。"""

    def __init__(self, message: str, *, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message}\n修复建议: {self.hint}" if self.hint else self.message


class ProviderError(AppError):
    """外部服务（LLM / Embedding / Rerank / 数据库）调用失败。

    original 保留原始异常，方便上层决定是否重试（例如超时 vs 鉴权失败）。
    """

    def __init__(self, provider: str, message: str, *, original: Exception | None = None) -> None:
        super().__init__(f"[{provider}] {message}")
        self.provider = provider
        self.message = message
        self.original = original
