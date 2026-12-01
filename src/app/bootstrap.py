"""进程启动时的统一初始化。

为什么要一个 bootstrap 层？
因为在 CLI、FastAPI、pytest 三种入口里，"启动时要做什么"应该完全一致：
日志格式、LangSmith 环境变量、未来还有数据库连接池预热。
把这些逻辑写在 main.py 里，脚本就享受不到；写在每个脚本里，就会慢慢发散。
"""

from __future__ import annotations

import logging

from rich.logging import RichHandler

from app.config import Settings, get_settings
from app.observability import LangSmithStatus, bootstrap_langsmith


def setup_logging(level: str = "INFO") -> None:
    """统一日志格式。rich 的好处是本地开发可读性高，异常栈带颜色和局部变量。

    幂等：重复调用不会叠加 handler（多次 import 或测试里反复调用都安全）。
    """
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level.upper(),
        format="%(message)s",
        datefmt="[%H:%M:%S]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False, markup=False)],
    )


def init_runtime(settings: Settings | None = None) -> LangSmithStatus:
    """启动期初始化，返回可观测性状态供 /health 展示。"""
    s = settings or get_settings()
    setup_logging(s.log_level)
    return bootstrap_langsmith(s)
