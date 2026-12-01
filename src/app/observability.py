"""LangSmith 接入：可观测性。

=== 这一层最重要的认知 ===

LangChain / LangGraph 内置了回调（callbacks）机制。只要进程环境变量里有：

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=lsv2_...
    LANGSMITH_PROJECT=你的项目名

那么**所有 Runnable、所有 tool、所有 graph 节点的调用都会自动上报**，
业务代码里一行埋点都不用写。这就是 LangSmith 相对 OpenTelemetry 手动埋点的最大优势：
零侵入，但代价是"它只懂 LangChain 生态"。

如果你想只追踪某一次调用（而不是全进程），另一种方式是显式传 tracer：

    from langchain_core.tracers import LangChainTracer
    chain.invoke(x, config={"callbacks": [LangChainTracer(project_name="debug")]})

本模块做三件事：
1. 把 Settings 里的配置同步进 os.environ（langsmith SDK 只认环境变量）；
2. 返回一个状态对象，让 /health 和冒烟脚本能展示"到底有没有真的开了追踪"；
3. 提供一个不依赖 API Key 的本地 trace 打印器（ConsoleCallbackHandler），
   这样 M0 就能在终端里看到 trace 长什么样 —— 学习可观测性的第一课。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from app.config import Settings, get_settings


@dataclass(frozen=True)
class LangSmithStatus:
    enabled: bool
    project: str
    reason: str

    def __bool__(self) -> bool:  # 方便 if status: ...
        return self.enabled


def bootstrap_langsmith(settings: Settings | None = None) -> LangSmithStatus:
    """把配置写进环境变量。进程内只需要在启动时调用一次。

    setdefault 而不是直接赋值：让"真实 shell 环境变量"优先于 .env，
    这是 12-factor app 的惯例，容器/CI 里注入的值不会被本地文件覆盖。
    """
    s = settings or get_settings()

    if not s.langsmith_tracing:
        # 关键：load_dotenv 已经把 LANGSMITH_TRACING=true 写进了 os.environ，
        # 而 langsmith SDK 是直接读环境变量的。如果不显式关掉，它就会带着空 Key
        # 尝试上报，刷出一堆 401 错误。所以"未开启"必须落成环境变量 false。
        os.environ["LANGSMITH_TRACING"] = "false"
        return LangSmithStatus(False, s.langsmith_project, "LANGSMITH_TRACING=false，未开启追踪")

    api_key = s.langsmith_api_key.get_secret_value().strip()
    if not api_key:
        # 同上：.env 里 tracing=true 但 Key 为空时，必须显式关闭，否则 SDK 会空跑上报
        os.environ["LANGSMITH_TRACING"] = "false"
        return LangSmithStatus(
            False,
            s.langsmith_project,
            "缺少 LANGSMITH_API_KEY，追踪已跳过（不影响业务，但看不到链路）",
        )

    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", s.langsmith_project)
    if s.langsmith_endpoint:
        os.environ.setdefault("LANGSMITH_ENDPOINT", s.langsmith_endpoint)

    return LangSmithStatus(True, s.langsmith_project, "已开启，调用会自动上报")


def console_tracer():
    """本地 trace 打印器：不需要任何 Key，直接在终端看 run 树。

    适合学习"一次 invoke 内部到底跑了哪些步骤"，也是 CI 里调试的可视化手段。
    """
    from langchain_core.tracers import ConsoleCallbackHandler

    return ConsoleCallbackHandler()
