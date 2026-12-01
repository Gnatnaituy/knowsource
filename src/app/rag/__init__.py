"""RAG 层（M1 已完成）。

链路：loader（解析） -> splitter（分块） -> embeddings（向量化）
      -> store（pgvector） -> pipeline（摄取 / 问答）

    loader.py    文件解析：PDF / Markdown / TXT -> Document（带 source/page/hash 元数据）
    splitter.py  中文友好的递归分块，补充 chunk_index
    prompts.py   RAG prompt、上下文拼装、引用编号抽取
    store.py     pgvector 封装：写入、按来源删除（增量更新）、检索、统计
    pipeline.py  两条主链：ingest_path（离线摄取）、answer（在线问答）
    models.py    内部数据结构（RetrievedChunk / IngestReport / AnswerResult）

M2 会在这层上加：混合检索（BM25 + 向量 RRF）、rerank、query 改写、评估脚本。
"""
