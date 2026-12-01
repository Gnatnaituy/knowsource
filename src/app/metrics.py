"""运行时指标：请求量、延迟分位数、token 用量、按路由/状态分组。

=== 为什么 LLM 应用必须自带指标 ===

传统 Web 服务看 QPS/错误率/延迟就够了；LLM 应用还多两个维度：
- **成本**：token 用量随对话长度、工具循环次数波动，不做统计就不知道钱花在哪；
- **行为**：同一个问题可能走"知识库"或"闲聊"路由，比例变化说明路由在漂移。

本模块是进程内、零依赖的轻量实现（适合单实例学习工程）：
- 延迟用滑动窗口 + P50/P95，而不是只看平均（平均会被长尾掩盖）；
- token 用量通过 LangChain callback（`on_llm_end`）采集，不用改业务代码；
- 生产环境应该上报到 Prometheus/OTel，这里只讲原理和最小实现。
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.llm_calls += other.llm_calls


def _extract_usage(response: Any) -> TokenUsage:
    """从 LLMResult 里累计 token 用量（兼容多个 generation）。"""
    usage = TokenUsage()
    try:
        for generation_list in getattr(response, "generations", []) or []:
            for generation in generation_list:
                message = getattr(generation, "message", None)
                metadata = getattr(message, "usage_metadata", None) or {}
                usage.prompt_tokens += int(metadata.get("input_tokens") or 0)
                usage.completion_tokens += int(metadata.get("output_tokens") or 0)
                usage.llm_calls += 1
    except (TypeError, ValueError):
        pass
    return usage


class UsageCollector(BaseCallbackHandler):
    """挂在一次图调用上的 token 采集器。

    用 callback 的好处：不用改 agent/图的代码，LangChain 所有模型调用都会经过这里
    （包括路由、评分、摘要、工具循环里的每一次 LLM 调用）。
    """

    def __init__(self) -> None:
        super().__init__()
        self.usage = TokenUsage()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:  # noqa: ARG002
        self.usage.add(_extract_usage(response))


@dataclass
class ServiceMetrics:
    """进程内指标（线程安全）。"""

    window: int = 500
    _latencies: deque[int] = field(default_factory=lambda: deque(maxlen=500))
    _requests: int = 0
    _errors: int = 0
    _interrupted: int = 0
    _tokens_prompt: int = 0
    _tokens_completion: int = 0
    _status: dict[str, int] = field(default_factory=dict)
    _routes: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(
        self,
        *,
        latency_ms: int,
        status: str,
        route: str = "",
        usage: TokenUsage | None = None,
        error: bool = False,
    ) -> None:
        with self._lock:
            self._requests += 1
            self._latencies.append(max(0, latency_ms))
            self._status[status] = self._status.get(status, 0) + 1
            if route:
                self._routes[route] = self._routes.get(route, 0) + 1
            if error:
                self._errors += 1
            if status == "interrupted":
                self._interrupted += 1
            if usage is not None:
                self._tokens_prompt += usage.prompt_tokens
                self._tokens_completion += usage.completion_tokens

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = sorted(self._latencies)
            requests = self._requests
            prompt_tokens = self._tokens_prompt
            completion_tokens = self._tokens_completion
            status = dict(self._status)
            routes = dict(self._routes)
            errors = self._errors
            interrupted = self._interrupted

        def percentile(values: list[int], ratio: float) -> int:
            if not values:
                return 0
            index = min(len(values) - 1, max(0, int(round(ratio * (len(values) - 1)))))
            return values[index]

        return {
            "requests": requests,
            "errors": errors,
            "interrupted": interrupted,
            "status": status,
            "routes": routes,
            "latency_ms": {
                "avg": round(sum(latencies) / len(latencies), 1) if latencies else 0,
                "p50": percentile(latencies, 0.5),
                "p95": percentile(latencies, 0.95),
                "max": latencies[-1] if latencies else 0,
                "samples": len(latencies),
            },
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": prompt_tokens + completion_tokens,
                "avg_per_request": round((prompt_tokens + completion_tokens) / requests, 1)
                if requests
                else 0,
            },
        }


_metrics = ServiceMetrics()


def get_metrics() -> ServiceMetrics:
    return _metrics


def reset_metrics() -> None:
    global _metrics
    _metrics = ServiceMetrics()
