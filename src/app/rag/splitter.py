"""分块：把长文档切成适合检索的小块。

=== 为什么这件事比看起来难 ===

LLM 的上下文有限，所以必须切；但切法直接决定检索质量，这里有三组真实矛盾：

1. **块大 vs 块小**
   - 块太小：语义不完整（"退款 7 天"被切成"退款"和"7 天"），检索命中但答不对；
   - 块太大：一个块里混着多个主题，向量被"平均"，检索不精准，还会挤占上下文。

2. **切在语义边界 vs 切在固定长度**
   - 固定窗口简单，但会把句子劈开；
   - 按段落/句子切更自然，但要处理超长段落。
   所以 LangChain 用 `RecursiveCharacterTextSplitter`：**优先按大分隔符切，切不动再降级**。

3. **中文的分隔符问题**
   `RecursiveCharacterTextSplitter` 默认分隔符是英文习惯（`\n\n`、`\n`、`. `、` `）。
   中文长句里没有空格、句号后面也不带空格，结果整段被当成"不可切"，一个 chunk 塞几百字。
   **必须自己加中文标点作为分隔符**——这是中文 RAG 最常见的隐蔽坑。

=== M1 的取舍 ===

先做"固定大小 + 重叠 + 中文分隔符"这一档，够用、可解释。
M2 再对比：语义分块、按标题结构的父子块（parent-child），并用评估集量化差异。

`chunk_overlap` 的作用：相邻块重叠一部分，避免关键句正好落在切口上。
代价是存储和召回冗余，通常取 chunk_size 的 10%~20%。
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings

# 小于这个长度的块基本都是目录行、页眉、装饰符号，没有检索价值
MIN_CHUNK_CHARS = 24

# 见模块 docstring 第 3 点：中文必须补这些分隔符
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "：", "，", ",", " ", ""]


def get_splitter(settings: Settings | None = None) -> RecursiveCharacterTextSplitter:
    s = settings or get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=s.rag_chunk_size,
        chunk_overlap=s.rag_chunk_overlap,
        separators=CHINESE_SEPARATORS,
        # 记录每个块在原文中的起始字符位置，便于以后高亮定位
        add_start_index=True,
        strip_whitespace=True,
    )


def split_documents(
    documents: list[Document],
    *,
    settings: Settings | None = None,
) -> list[Document]:
    """把文档切成块，并补上 `chunk_index`。

    chunk_index 按**单个 source 内**编号（不是全局），
    这样引用可以写成"《退款政策》第 3 段"，而不是"第 47 块"。
    """
    splitter = get_splitter(settings)
    raw_chunks = splitter.split_documents(documents)

    counters: dict[str, int] = {}
    chunks: list[Document] = []
    for doc in raw_chunks:
        text = doc.page_content.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue

        metadata = dict(doc.metadata)
        source = str(metadata.get("source", ""))
        index = counters.get(source, 0)
        counters[source] = index + 1

        metadata["chunk_index"] = index
        metadata["char_len"] = len(text)
        chunks.append(Document(page_content=text, metadata=metadata))

    return chunks
