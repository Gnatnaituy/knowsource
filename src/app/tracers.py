"""把 LangChain 的 run 树打印成人类可读的缩进树。

=== 这一课在学什么 ===

LangChain 的每一次调用都会触发一串 callback 事件：

    on_chain_start -> on_prompt_* -> on_chat_model_start -> on_llm_end -> on_chain_end

LangSmith 的本质就是：**收集这些事件 + 存起来 + 做成 UI**。
理解了回调，你就理解了可观测性的第一性原理；自己写一个 handler，
也让你在不能上网/不想开 SaaS 时仍有 trace 可看。

内置的 `ConsoleCallbackHandler` 会把所有事件序列化成 JSON 全量打印，
调试够用但噪音很大。这里实现一个"只关心结构"的版本：

    ▶ chain: RunnableSequence
      ▶ prompt: ChatPromptTemplate
      ✓ prompt  (0 ms)
      ▶ chat: FakeListChatModel  messages=2
      ✓ chat  (1 ms)  tokens: in=0 out=0
      ▶ parser: StrOutputParser
      ✓ parser  (0 ms)
    ✓ chain  (4 ms)

M3 之后工具调用也会以 `tool:` 前缀出现在这棵树上。
"""

from __future__ import annotations

import sys
import time
from typing import Any, TextIO

from langchain_core.callbacks import BaseCallbackHandler

_ICON_START = "▶"
_ICON_OK = "✓"
_ICON_FAIL = "✗"


class PrettyTraceHandler(BaseCallbackHandler):
    """只打印 run 的层级与耗时，不打印 payload。"""

    def __init__(self, *, stream: TextIO | None = None, show_inputs: bool = False) -> None:
        super().__init__()
        self._out = stream or sys.stdout
        self._show_inputs = show_inputs
        self._depth: dict[Any, int] = {}
        self._started_at: dict[Any, float] = {}
        self._names: dict[Any, str] = {}
        # 让回调同步执行，保证打印顺序和真实执行顺序一致
        self.run_inline = True

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _write(self, text: str) -> None:
        print(text, file=self._out, flush=True)

    def _run_name(self, serialized: Any, kwargs: dict, fallback: str) -> str:
        if kwargs.get("name"):
            return str(kwargs["name"])
        if isinstance(serialized, dict):
            if serialized.get("name"):
                return str(serialized["name"])
            ids = serialized.get("id")
            if isinstance(ids, list) and ids:
                return str(ids[-1])
        return fallback

    def _begin(
        self, kind: str, name: str, run_id: Any, parent_run_id: Any, extra: str = ""
    ) -> None:
        depth = 0 if parent_run_id is None else self._depth.get(parent_run_id, 0) + 1
        self._depth[run_id] = depth
        self._started_at[run_id] = time.perf_counter()
        self._names[run_id] = f"{kind}: {name}"
        self._write(f"{'  ' * depth}{_ICON_START} {kind}: {name}{extra}")

    def _finish(self, run_id: Any, icon: str, extra: str = "") -> None:
        depth = self._depth.get(run_id, 0)
        started = self._started_at.pop(run_id, None)
        elapsed = f" ({_ms(started)} ms)" if started else ""
        label = self._names.pop(run_id, "")
        self._write(f"{'  ' * depth}{icon} {label}{elapsed}{('  ' + extra) if extra else ''}")
        self._depth.pop(run_id, None)

    # ------------------------------------------------------------------
    # chain / prompt / parser
    # ------------------------------------------------------------------
    def on_chain_start(
        self, serialized: Any, inputs: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        name = self._run_name(serialized, kwargs, "Runnable")
        self._begin("chain", name, run_id, parent_run_id)
        if self._show_inputs and self._depth.get(run_id, 0) == 0:
            self._write(f"  inputs: {_short(inputs)}")

    def on_chain_end(
        self, outputs: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        extra = f"output: {_short(outputs)}" if self._show_inputs else ""
        self._finish(run_id, _ICON_OK, extra)

    def on_chain_error(
        self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, _ICON_FAIL, f"{type(error).__name__}: {error}")

    # ------------------------------------------------------------------
    # LLM / ChatModel
    # ------------------------------------------------------------------
    def on_chat_model_start(
        self,
        serialized: Any,
        messages: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        name = self._run_name(serialized, kwargs, "ChatModel")
        try:
            count = len(messages[0]) if messages else 0
        except TypeError:
            count = 0
        self._begin("chat", name, run_id, parent_run_id, extra=f"  messages={count}")

    def on_llm_end(
        self, response: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        usage = _extract_usage(response)
        self._finish(run_id, _ICON_OK, usage)

    def on_llm_error(
        self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, _ICON_FAIL, f"{type(error).__name__}: {error}")

    # ------------------------------------------------------------------
    # 工具（M3 才会用到，先写好，届时直接观察）
    # ------------------------------------------------------------------
    def on_tool_start(
        self,
        serialized: Any,
        input_str: str,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        name = self._run_name(serialized, kwargs, "Tool")
        self._begin("tool", name, run_id, parent_run_id, extra=f"  {_short(input_str)}")

    def on_tool_end(
        self, output: Any, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, _ICON_OK, _short(output))

    def on_tool_error(
        self, error: BaseException, *, run_id: Any, parent_run_id: Any = None, **kwargs: Any
    ) -> None:
        self._finish(run_id, _ICON_FAIL, f"{type(error).__name__}: {error}")


def _ms(started: float) -> str:
    return f"{(time.perf_counter() - started) * 1000:.0f}"


def _short(value: Any, limit: int = 60) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def _extract_usage(response: Any) -> str:
    """从 LLMResult 里取 token 用量，教学用：让你看到一次调用花了多少 token。"""
    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        if usage:
            return f"tokens: in={usage.get('input_tokens')} out={usage.get('output_tokens')}"
    except (IndexError, AttributeError):
        pass
    return ""
