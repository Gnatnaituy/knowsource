"""测试替身：离线、确定性、零成本。

=== 为什么需要"脚本化模型" ===

测试 agent 循环时，我们希望：
- 不花 API 钱、不受网络影响；
- 结果确定：模型"第 1 步调工具、第 2 步给答案"，每次都一样；
- 能断言"模型看到的消息是什么样的"（比如 PII 是否被脱敏）。

`ScriptedToolCallingModel` 就是干这个的：按预设脚本返回 AIMessage，
同时记录它收到的消息和绑定的工具。这和"mock HTTP 客户端"是同一个思路，
只是替换的是 LLM 这一层。

`StubStore` 让知识库工具在无数据库的情况下也能被测。
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field, PrivateAttr


class ScriptedToolCallingModel(BaseChatModel):
    """按脚本依次返回 AIMessage 的假模型。"""

    responses: list[AIMessage] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)
    seen_messages: list[list[BaseMessage]] = Field(default_factory=list)

    _index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._index >= len(self.responses):
            raise RuntimeError(
                f"脚本已用完（已返回 {self._index} 次，共 {len(self.responses)} 条）。"
                "说明 agent 比预期多循环了一步。"
            )
        self.seen_messages.append(list(messages))
        message = self.responses[self._index]
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        """把脚本消息拆成字符块，模拟真实模型的 token 流。"""
        if self._index >= len(self.responses):
            raise RuntimeError("脚本已用完")
        self.seen_messages.append(list(messages))
        message = self.responses[self._index]
        self._index += 1

        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_calls=message.tool_calls)
            )
            return

        text = message.content if isinstance(message.content, str) else ""
        for start in range(0, len(text), 4):
            yield ChatGenerationChunk(message=AIMessageChunk(content=text[start : start + 4]))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        for chunk in self._stream(messages, stop, run_manager, **kwargs):
            yield chunk

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedToolCallingModel:
        # create_agent 会用 bind_tools 把工具 schema 交给模型；这里只记录，便于断言
        self.bound_tool_names = [getattr(item, "name", str(item)) for item in (tools or [])]
        return self


class StubStore:
    """最小知识库替身：满足检索链路依赖，但不连数据库。"""

    def __init__(self, documents: list[Document], *, collection: str = "stub") -> None:
        self._documents = documents
        self.collection_name = collection

    def similarity_search(self, query: str, *, k: int | None = None, **_kwargs: Any):
        limit = k or len(self._documents)
        return [(doc, 0.9) for doc in self._documents[:limit]]

    def all_documents(self) -> list[Document]:
        return list(self._documents)

    def index_signature(self) -> tuple[int, str]:
        return (len(self._documents), "stub-v1")
