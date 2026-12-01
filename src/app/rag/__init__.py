"""RAG 包 —— M1 开始填充。

规划中的模块（先看目录，心里有数）：

    loader.py       文档解析：PDF / Markdown / 网页 -> 纯文本 + 元信息
    splitter.py     分块策略：固定窗口 / 语义分块 / 父子块（parent-child）
    store.py        pgvector 读写封装（含建表、增量更新、删除）
    retriever.py    混合检索：向量 + BM25，RRF 融合，元数据过滤
    pipeline.py     ingest（离线）与 answer（在线）两条主链
    prompts.py      prompt 模板集中管理（方便做版本对比实验）

M1 的验收标准：给它一个 PDF，它能回答"退款政策是几天"，并给出引用出处。
"""
