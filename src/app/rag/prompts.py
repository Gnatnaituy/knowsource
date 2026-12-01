"""RAG 的 prompt 设计。

=== 一个 RAG prompt 要解决的四个问题 ===

1. **约束知识来源**：不让模型用"自己的知识"补充事实（否则幻觉无法追溯）。
2. **要求引用**：每个结论标注编号，用户能核对，你也能评估"引用是否正确"。
3. **允许说不知道**：不给"必须回答"的压力，否则模型会硬编。这一条对客服/制度类场景尤其重要。
4. **控制格式**：步骤用列表、结论在前、长度适度——这些都应该写进 prompt 而不是靠"感觉"。

=== 引用是怎么工作的 ===

我们不是让模型生成文件名/页码（它一定会编），而是：
- 检索到的每个片段在 context 里编号 [1] [2] ...；
- 模型只需要输出编号；
- 真正的来源/页码由我们根据编号从元数据里查出来（见 `pipeline.answer`）。

**原则：凡是能从数据里确定的事实，不要让模型生成。** 这句话贯穿整个项目。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate

RAG_SYSTEM_PROMPT = """你是一个严谨的企业知识库助手，只依据「参考资料」回答问题。

规则：
1. 只使用参考资料中的信息作答，不要用你自己的知识补充事实；
2. 每个结论后面标注引用编号，格式如 [1] 或 [1][3]；
3. 如果参考资料不足以回答，直接回答"根据现有资料无法确定"，并说明还缺什么信息；
4. 不要编造文档名、页码、日期、金额等细节；
5. 用中文回答；有步骤时用有序列表，结论放最前面。"""

HUMAN_TEMPLATE = """参考资料：
{context}

用户问题：{question}"""

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


@lru_cache(maxsize=1)
def get_prompt() -> ChatPromptTemplate:
    """prompt 只构建一次。M2 做版本对比时，这里会改成"按名字取不同 prompt"。"""
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", HUMAN_TEMPLATE),
        ]
    )


def format_context(
    chunks: Sequence[Document],
    *,
    max_chars: int = 8000,
) -> str:
    """把片段拼成带编号的参考资料，并做长度兜底。

    超长时**丢弃尾部**而不是截断某一段的中间：宁可少给一段完整资料，
    也不要给模型一段断头去尾的残句。
    """
    blocks: list[str] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.metadata
        location = f"来源：{metadata.get('source', '未知')}"
        if metadata.get("page"):
            location += f" · 第 {metadata['page']} 页"
        if "chunk_index" in metadata:
            location += f" · 第 {int(metadata['chunk_index']) + 1} 段"

        block = f"[{index}] （{location}）\n{chunk.page_content}"
        if blocks and used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)

    return "\n\n".join(blocks)


def build_messages(question: str, context: str) -> list[BaseMessage]:
    return get_prompt().format_messages(question=question, context=context)


def extract_citations(answer: str) -> list[int]:
    """从答案里抽出引用编号，去重并保持出现顺序。

    只做"抽取"不做"校验"：校验（编号是否超出范围、引用是否真的支持结论）
    在 pipeline 和 M4 的引用校验节点里做。
    """
    seen: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)
    return seen
