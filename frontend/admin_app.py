"""Streamlit 管理台（M6 可选）：知识库 / 记忆 / 工单 / 指标 / 评估门禁。

启动：
    make admin      # http://127.0.0.1:8502
    # 或 uv run --extra ui streamlit run frontend/admin_app.py --server.port 8502

前提：先 make api 起后端；如果后端配置了 API_ACCESS_KEY，写操作需在侧边栏
填写同一个 Key（读接口不校验）。

设计原则：管理台不直接连数据库/记忆库，全部走后端管理 API——
和后端保持同一份权限/校验逻辑，也避免 Streamlit 进程和 API 进程状态不一致。
"""

from __future__ import annotations

import os

import streamlit as st

from app import frontend_client

st.set_page_config(page_title="知源 KnowSource · 管理台", page_icon="🛠️", layout="wide")

DEFAULT_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def _sidebar() -> tuple[str, str | None]:
    with st.sidebar:
        st.title("🛠️ 管理台")
        st.caption("知识库 · 记忆 · 工单 · 指标 · 门禁")
        base_url = st.text_input("后端地址", value=DEFAULT_BASE_URL)
        api_key = st.text_input("API Key（后端开启鉴权时必填）", type="password") or None
        st.divider()
        st.caption("写操作：删除文档、清空记忆、更新工单、摄取、跑门禁")
        st.caption("全部通过后端管理 API，和用户端共用校验逻辑。")
    return base_url, api_key


def _error(exc: Exception) -> None:
    st.error(str(exc))


# ======================================================================
# 总览
# ======================================================================
def _overview(base_url: str, api_key: str | None) -> None:
    st.subheader("系统总览")

    try:
        ready = frontend_client.ready(base_url, api_key=api_key)
        st.caption("依赖健康检查")
        st.json(ready)
    except frontend_client.ApiError as exc:
        _error(exc)

    try:
        metrics = frontend_client.metrics(base_url, api_key=api_key)
        latency = metrics.get("latency_ms", {})
        tokens = metrics.get("tokens", {})
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("请求数", metrics.get("requests", 0))
        col2.metric("P95 延迟", f"{latency.get('p95', 0)} ms")
        col3.metric("Token 总量", f"{tokens.get('total', 0):,}")
        col4.metric("待审批/中断", metrics.get("interrupted", 0))

        routes = metrics.get("routes") or {}
        if routes:
            st.caption("路由分布")
            st.dataframe(
                [{"路由": key, "次数": value} for key, value in routes.items()],
                use_container_width=True,
                hide_index=True,
            )
    except frontend_client.ApiError as exc:
        _error(exc)

    try:
        stats = frontend_client.stats(base_url, api_key=api_key)
        col1, col2, col3 = st.columns(3)
        col1.metric("知识库块数", stats.get("chunks", 0))
        col2.metric("来源文件数", stats.get("sources", 0))
        col3.metric("Collection", stats.get("collection", "-"))
        with st.expander("完整配置快照"):
            st.json(stats)
    except frontend_client.ApiError as exc:
        _error(exc)


# ======================================================================
# 知识库
# ======================================================================
def _knowledge(base_url: str, api_key: str | None) -> None:
    st.subheader("知识库文档")

    try:
        documents = frontend_client.documents(base_url, api_key=api_key)
    except frontend_client.ApiError as exc:
        _error(exc)
        return

    if not documents:
        st.info("知识库为空。先在下方的「摄取文档」或运行 make ingest。")
    else:
        st.caption(f"共 {len(documents)} 个来源文件、{sum(d['chunks'] for d in documents)} 个块")
        for document in documents:
            col1, col2 = st.columns([6, 1])
            col1.markdown(f"`{document['source']}` · {document['chunks']} 块")
            if col2.button("删除", key=f"del-doc-{document['source']}"):
                try:
                    result = frontend_client.delete_document(
                        base_url, document["source"], api_key=api_key
                    )
                    st.success(f"已删除 {result['deleted']} 个块：{document['source']}")
                    st.rerun()
                except frontend_client.ApiError as exc:
                    _error(exc)

    st.divider()
    st.subheader("摄取文档")
    st.caption("路径必须是 data/ 目录下的文件或目录（后端有路径白名单校验）。")
    path = st.text_input("路径", value="data/raw")
    force = st.checkbox("强制重新摄取（忽略 sha256 未变化）", value=False)
    if st.button("开始摄取", type="primary"):
        try:
            with st.spinner("解析 / 分块 / 嵌入中…"):
                report = frontend_client.ingest(base_url, path, force=force, api_key=api_key)
            st.success("摄取完成")
            st.json(report)
        except frontend_client.ApiError as exc:
            _error(exc)


# ======================================================================
# 记忆
# ======================================================================
def _memories(base_url: str, api_key: str | None) -> None:
    st.subheader("长期记忆")
    st.caption("按用户 ID 隔离；删除即生效（下一轮对话不再召回）。")
    user_id = st.text_input("用户 ID", value="demo-user")

    try:
        items = frontend_client.memories(base_url, user_id, api_key=api_key)
    except frontend_client.ApiError as exc:
        _error(exc)
        return

    if not items:
        st.info("该用户还没有长期记忆。")
        return

    st.caption(f"共 {len(items)} 条")
    for item in items:
        col1, col2 = st.columns([6, 1])
        col1.markdown(f"**{item['category']}** · {item['text']}")
        col1.caption(f"key: {item['key']} · {item['created_at']}")
        if col2.button("删除", key=f"del-mem-{item['key']}"):
            try:
                frontend_client.forget_memory(base_url, user_id, item["key"], api_key=api_key)
                st.rerun()
            except frontend_client.ApiError as exc:
                _error(exc)

    if st.button("清空该用户全部记忆", type="secondary"):
        try:
            result = frontend_client.clear_memories(base_url, user_id, api_key=api_key)
            st.success(f"已删除 {result['deleted']} 条记忆")
            st.rerun()
        except frontend_client.ApiError as exc:
            _error(exc)


# ======================================================================
# 工单
# ======================================================================
def _tickets(base_url: str, api_key: str | None) -> None:
    st.subheader("工单")
    st.caption("演示后台是内存 mock：工单只存在于当前 API 进程，重启后端会清空。")
    try:
        items = frontend_client.tickets(base_url, api_key=api_key)
    except frontend_client.ApiError as exc:
        _error(exc)
        return

    if not items:
        st.info("暂无工单。可以在用户端让它「给订单建工单」并审批通过。")
        return

    st.dataframe(items, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("更新工单状态")
    ticket_ids = [item["ticket_id"] for item in items]
    col1, col2, col3 = st.columns([2, 2, 1])
    ticket_id = col1.selectbox("工单", ticket_ids)
    new_status = col2.selectbox("新状态", ["待客服处理", "处理中", "已解决", "已关闭"])
    if col3.button("更新", type="primary"):
        try:
            updated = frontend_client.update_ticket(
                base_url, ticket_id, new_status, api_key=api_key
            )
            st.success(f"{updated['ticket_id']} → {updated['status']}")
            st.rerun()
        except frontend_client.ApiError as exc:
            _error(exc)


# ======================================================================
# 评估门禁
# ======================================================================
def _eval_gate(base_url: str, api_key: str | None) -> None:
    st.subheader("离线检索门禁")
    st.caption(
        "BM25 + 固定语料，确定性计算，不花 token；CI 用的就是同一套逻辑。"
        "全量/LLM 评估请在本地运行 make eval-full。"
    )
    top_k = st.slider("top_k", min_value=1, max_value=10, value=5)
    if st.button("运行门禁", type="primary"):
        try:
            with st.spinner("计算中…"):
                result = frontend_client.eval_gate(base_url, top_k=top_k, api_key=api_key)
        except frontend_client.ApiError as exc:
            _error(exc)
            return

        metrics = result.get("metrics") or {}
        st.dataframe(
            [{"指标": key, "实测": value} for key, value in metrics.items()],
            use_container_width=True,
            hide_index=True,
        )
        if result.get("failures"):
            st.error(f"门禁失败：{', '.join(result['failures'])}")
        else:
            st.success(f"门禁通过（{result.get('cases', 0)} 题）")


def main() -> None:
    base_url, api_key = _sidebar()
    st.title("知源 KnowSource · 后端管理台")
    st.caption("M6 扩展：管理能力全部走后端 API，和用户端共用同一份校验逻辑。")

    tabs = st.tabs(["📊 总览", "📚 知识库", "🧠 记忆", "🎫 工单", "🧪 评估门禁"])
    with tabs[0]:
        _overview(base_url, api_key)
    with tabs[1]:
        _knowledge(base_url, api_key)
    with tabs[2]:
        _memories(base_url, api_key)
    with tabs[3]:
        _tickets(base_url, api_key)
    with tabs[4]:
        _eval_gate(base_url, api_key)


if __name__ == "__main__":
    main()
