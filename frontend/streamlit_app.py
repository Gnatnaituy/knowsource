"""Streamlit 前端（M6）：对话 + 引用卡片 + 审批按钮 + 流式输出 + 运行指标。

启动：
    make ui
    # 或 uv run --extra ui streamlit run frontend/streamlit_app.py

依赖后端：make api（默认 http://127.0.0.1:8000）。

!! 注意文件名：不能叫 app.py !!
`streamlit run`（以及 `python frontend/xxx.py`）会把**脚本所在目录**插到 sys.path[0]，
如果这里叫 app.py，`from app import frontend_client` 会先找到 frontend/app.py 自己，
把已安装的 app 包遮住 → ImportError: partially initialized module 'app'。
所以入口文件用流式专属名字，避免与包名冲突。
"""

from __future__ import annotations

import json
import os

import streamlit as st

from app import frontend_client

st.set_page_config(page_title="星海智能客服 · AI Demo", page_icon="🤖", layout="wide")

DEFAULT_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("pending", None)


def _new_chat() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = None
    st.session_state.pending = None


def _render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"📚 引用来源（{len(citations)} 条）", expanded=False):
        for item in citations:
            location = item.get("source", "未知")
            if item.get("page"):
                location += f" · 第 {item['page']} 页"
            location += f" · 第 {int(item.get('chunk_index', 0)) + 1} 段"
            score = item.get("score")
            st.markdown(f"**[{item.get('index')}]** `{location}` · 相关度 {score}")
            st.caption(
                item.get("text", "")[:400] + ("…" if len(item.get("text", "")) > 400 else "")
            )
            st.divider()


def _render_assistant(message: dict) -> None:
    st.markdown(message.get("content") or "（无文本回答）")
    steps = message.get("steps") or []
    if steps:
        with st.expander("🧭 执行路径", expanded=False):
            st.code(" → ".join(steps))
    _render_citations(message.get("citations") or message.get("retrieved") or [])
    meta = []
    if message.get("route"):
        meta.append(f"路由 `{message['route']}`")
    if message.get("latency_ms"):
        meta.append(f"{message['latency_ms']} ms")
    if message.get("total_tokens"):
        meta.append(f"{message['total_tokens']} tokens")
    if meta:
        st.caption(" · ".join(meta))


def _append_assistant(payload: dict) -> None:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": payload.get("answer", ""),
            "steps": payload.get("steps") or [],
            "retrieved": payload.get("retrieved") or [],
            "citations": payload.get("retrieved") or payload.get("citations") or [],
            "route": payload.get("route"),
            "citation_ok": payload.get("citation_ok"),
            "latency_ms": payload.get("latency_ms"),
            "total_tokens": payload.get("total_tokens"),
        }
    )


def _handle_result(payload: dict, base_url: str, api_key: str | None) -> None:
    st.session_state.thread_id = payload.get("thread_id")
    if payload.get("status") == "interrupted":
        st.session_state.pending = payload.get("pending_actions") or []
        _append_assistant(
            {
                "answer": "⏸ 该操作需要人工审批，请在下方确认。",
                "steps": payload.get("steps"),
                "retrieved": payload.get("retrieved"),
                "route": payload.get("route"),
            }
        )
    else:
        st.session_state.pending = None
        _append_assistant(payload)


def _run_sync(prompt: str, base_url: str, api_key: str | None, user_id: str) -> None:
    with st.spinner("正在检索、调用工具、生成回答…"):
        payload = frontend_client.chat(
            base_url,
            prompt,
            thread_id=st.session_state.thread_id,
            user_id=user_id,
            api_key=api_key,
        )
    _handle_result(payload, base_url, api_key)


def _run_stream(prompt: str, base_url: str, api_key: str | None, user_id: str) -> None:
    with st.chat_message("assistant"):
        status = st.empty()
        output = st.empty()
        tokens: list[str] = []
        final: dict | None = None
        for event in frontend_client.stream_chat(
            base_url,
            prompt,
            thread_id=st.session_state.thread_id,
            user_id=user_id,
            api_key=api_key,
        ):
            kind = event.get("event")
            if kind == "node":
                status.caption(f"⏳ 正在执行：{event.get('node')}")
            elif kind == "token":
                tokens.append(str(event.get("text", "")))
                output.markdown("".join(tokens) + "▌")
            elif kind == "done":
                final = event
            elif kind == "interrupted":
                final = dict(event, status="interrupted")
            elif kind == "error":
                raise frontend_client.ApiError(event.get("message", "流式错误"))

    if final is None:
        raise frontend_client.ApiError("流式响应意外结束")
    if tokens:
        final["answer"] = "".join(tokens)
    if final.get("status") == "interrupted":
        final.setdefault("answer", "⏸ 该操作需要人工审批。")
        final.setdefault("pending_actions", final.get("pending_actions") or [])
    _handle_result(final, base_url, api_key)


def _render_approval(base_url: str, api_key: str | None) -> None:
    pending = st.session_state.pending or []
    if not pending:
        return

    st.warning("以下动作会修改外部系统，需要人工审批：")
    for index, action in enumerate(pending):
        st.markdown(f"**{index + 1}. `{action.get('name')}`**")
        st.code(json.dumps(action.get("arguments"), ensure_ascii=False, indent=2))
    col_approve, col_reject = st.columns(2)
    if col_approve.button("✅ 批准执行", type="primary", use_container_width=True):
        payload = frontend_client.approve(
            base_url, st.session_state.thread_id, decision="approve", api_key=api_key
        )
        _handle_result(payload, base_url, api_key)
        st.rerun()
    if col_reject.button("❌ 拒绝", use_container_width=True):
        payload = frontend_client.approve(
            base_url,
            st.session_state.thread_id,
            decision="reject",
            message="用户在前端拒绝了该操作",
            api_key=api_key,
        )
        _handle_result(payload, base_url, api_key)
        st.rerun()


def _render_sidebar() -> tuple[str, str, str | None, bool, bool]:
    with st.sidebar:
        st.title("🤖 星海智能客服")
        st.caption("M0–M6 学习工程 · RAG / Agent / LangGraph / LangSmith")
        base_url = st.text_input("后端地址", value=DEFAULT_BASE_URL)
        user_id = st.text_input("用户 ID（长期记忆按它隔离）", value="demo-user")
        api_key = st.text_input("API Key（可选）", type="password") or None
        show_steps = st.checkbox("显示执行路径", value=True)
        stream_mode = st.checkbox("流式输出（SSE）", value=True)

        if st.button("🆕 新对话", use_container_width=True):
            _new_chat()
            st.rerun()

        with st.expander("📊 运行指标", expanded=False):
            if st.button("刷新指标", use_container_width=True):
                try:
                    st.session_state["metrics"] = frontend_client.metrics(base_url, api_key=api_key)
                except frontend_client.ApiError as exc:
                    st.error(str(exc))
            metrics = st.session_state.get("metrics")
            if metrics:
                latency = metrics.get("latency_ms", {})
                tokens = metrics.get("tokens", {})
                st.metric("请求数", metrics.get("requests", 0))
                st.metric("P95 延迟", f"{latency.get('p95', 0)} ms")
                st.metric("Tokens", tokens.get("total", 0))
                routes = metrics.get("routes") or {}
                if routes:
                    st.caption("路由分布：" + " · ".join(f"{k}={v}" for k, v in routes.items()))

        with st.expander("🧠 长期记忆", expanded=False):
            try:
                items = frontend_client.memories(base_url, user_id, api_key=api_key)
            except frontend_client.ApiError as exc:
                st.error(str(exc))
                items = []
            if not items:
                st.caption("还没有长期记忆。试试：记住我的常用订单号是 A123")
            for item in items:
                row = st.columns([5, 1])
                row[0].caption(f"[{item.get('category')}] {item.get('text')}")
                if row[1].button("🗑", key=f"del-{item.get('key')}"):
                    frontend_client.forget_memory(base_url, user_id, item["key"], api_key=api_key)
                    st.rerun()

    return base_url, user_id, api_key, show_steps, stream_mode


def main() -> None:
    _init_state()
    base_url, user_id, api_key, show_steps, stream_mode = _render_sidebar()

    st.subheader("企业知识库 · 智能客服")
    if st.session_state.thread_id:
        st.caption(f"thread: `{st.session_state.thread_id}` · user: `{user_id}`")
    st.caption("可以问政策/产品问题、查订单，或说“记住：我的常用订单号是 A123”。")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant(message)

    _render_approval(base_url, api_key)

    prompt = st.chat_input("输入你的问题…")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        if stream_mode:
            _run_stream(prompt, base_url, api_key, user_id)
        else:
            _run_sync(prompt, base_url, api_key, user_id)
    except frontend_client.ApiError as exc:
        st.error(f"调用后端失败：{exc}")
    st.rerun()


if __name__ == "__main__":
    main()
