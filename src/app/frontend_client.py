"""前端调用后端 API 的客户端（Streamlit 用，也可被测试直接调用）。

为什么单独一层而不是在 UI 里直接写 httpx：
- SSE 解析逻辑可以被单元测试覆盖（UI 很难自动化测试）；
- UI 只关心"怎么展示"，不关心协议细节；
- 以后换前端（Next.js）时，这套协议说明仍然有效。

SSE 协议（本工程 /v1/chat/stream 的约定）：

    event: node
    data: {"event": "node", "node": "route"}

    event: token
    data: {"event": "token", "text": "**开", "node": "agent"}
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

import httpx


class ApiError(RuntimeError):
    """后端返回非 2xx。"""


def _headers(api_key: str | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _url(base_url: str, path: str) -> str:
    return base_url.rstrip("/") + path


def parse_sse_lines(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """把 SSE 文本行解析成事件字典（纯函数，便于测试）。

    - 空行表示一个事件结束；
    - 多行 data 用换行拼接；
    - 若 data 是 JSON 则解析，否则原样放进 raw 字段。
    """
    event_name: str | None = None
    data_lines: list[str] = []

    def build_event() -> dict[str, Any]:
        payload = "\n".join(data_lines)
        try:
            data = json.loads(payload) if payload else {}
        except json.JSONDecodeError:
            data = {"raw": payload}
        if isinstance(data, dict):
            data.setdefault("event", event_name or "message")
            return data
        return {"event": event_name or "message", "data": data}

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if not line.strip():
            if data_lines:
                yield build_event()
            event_name = None
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())

    if data_lines:
        yield build_event()


def _request_json(
    method: str,
    base_url: str,
    path: str,
    *,
    api_key: str | None = None,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """发请求并把网络错误统一转成 ApiError（后端没启动时 UI 友好提示）。"""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(
                method,
                _url(base_url, path),
                headers=_headers(api_key),
                json=payload,
                params=params,
            )
    except httpx.HTTPError as exc:
        raise ApiError(
            f"无法连接后端 {base_url}（{type(exc).__name__}）。请确认已执行 make api 启动后端。"
        ) from exc
    return _check(response)


def _check(response: httpx.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        detail = ""
        try:
            detail = str(response.json().get("detail", ""))
        except Exception:  # noqa: BLE001
            detail = response.text[:200]
        raise ApiError(f"HTTP {response.status_code}: {detail}")
    return response.json()


def chat(
    base_url: str,
    message: str,
    *,
    thread_id: str | None = None,
    user_id: str = "demo-user",
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    return _request_json(
        "POST",
        base_url,
        "/v1/chat",
        api_key=api_key,
        payload={"message": message, "thread_id": thread_id, "user_id": user_id},
        timeout=timeout,
    )


def approve(
    base_url: str,
    thread_id: str,
    *,
    decision: str = "approve",
    message: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    return _request_json(
        "POST",
        base_url,
        f"/v1/approvals/{thread_id}",
        api_key=api_key,
        payload={"decision": decision, "message": message},
        timeout=timeout,
    )


def stream_chat(
    base_url: str,
    message: str,
    *,
    thread_id: str | None = None,
    user_id: str = "demo-user",
    api_key: str | None = None,
    timeout: float = 180.0,
) -> Iterator[dict[str, Any]]:
    """流式对话：逐事件产出（node / token / interrupted / done / error）。"""
    payload = {"message": message, "thread_id": thread_id, "user_id": user_id}
    try:
        with (
            httpx.Client(timeout=timeout) as client,
            client.stream(
                "POST",
                _url(base_url, "/v1/chat/stream"),
                headers=_headers(api_key),
                json=payload,
            ) as response,
        ):
            if response.status_code >= 400:
                response.read()
                _check(response)
            yield from parse_sse_lines(response.iter_lines())
    except httpx.HTTPError as exc:
        raise ApiError(
            f"无法连接后端 {base_url}（{type(exc).__name__}）。请确认已执行 make api 启动后端。"
        ) from exc


def metrics(base_url: str, *, api_key: str | None = None) -> dict[str, Any]:
    return _request_json("GET", base_url, "/v1/metrics", api_key=api_key, timeout=15)


def memories(base_url: str, user_id: str, *, api_key: str | None = None) -> list[dict]:
    return _request_json(  # type: ignore[return-value]
        "GET", base_url, f"/v1/memories/{user_id}", api_key=api_key, timeout=15
    )


def forget_memory(
    base_url: str, user_id: str, key: str, *, api_key: str | None = None
) -> dict[str, Any]:
    return _request_json(
        "DELETE", base_url, f"/v1/memories/{user_id}/{key}", api_key=api_key, timeout=15
    )


# ======================================================================
# 管理台接口（M6 管理页）
# ======================================================================
def ready(base_url: str, *, api_key: str | None = None) -> dict[str, Any]:
    """依赖健康检查（DB / 模型连通性）。"""
    return _request_json("GET", base_url, "/health/ready", api_key=api_key, timeout=15)


def stats(base_url: str, *, api_key: str | None = None) -> dict[str, Any]:
    """知识库与模型配置概况。"""
    return _request_json("GET", base_url, "/v1/stats", api_key=api_key, timeout=15)


def documents(base_url: str, *, api_key: str | None = None) -> list[dict]:
    """知识库来源列表（每个文件的块数）。"""
    return _request_json("GET", base_url, "/v1/documents", api_key=api_key, timeout=15)  # type: ignore[return-value]


def delete_document(base_url: str, source: str, *, api_key: str | None = None) -> dict[str, Any]:
    """按来源删除文档（会同步失效 BM25 缓存）。"""
    return _request_json(
        "DELETE",
        base_url,
        "/v1/documents",
        api_key=api_key,
        params={"source": source},
        timeout=30,
    )


def ingest(
    base_url: str,
    path: str,
    *,
    collection: str | None = None,
    force: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """触发摄取（path 必须在 data/ 目录下）。"""
    return _request_json(
        "POST",
        base_url,
        "/v1/ingest",
        api_key=api_key,
        payload={"path": path, "collection": collection, "force": force},
        timeout=600,
    )


def tickets(base_url: str, *, api_key: str | None = None) -> list[dict]:
    return _request_json("GET", base_url, "/v1/tickets", api_key=api_key, timeout=15)  # type: ignore[return-value]


def update_ticket(
    base_url: str, ticket_id: str, status: str, *, api_key: str | None = None
) -> dict[str, Any]:
    return _request_json(
        "PATCH",
        base_url,
        f"/v1/tickets/{ticket_id}",
        api_key=api_key,
        payload={"status": status},
        timeout=15,
    )


def clear_memories(base_url: str, user_id: str, *, api_key: str | None = None) -> dict[str, Any]:
    return _request_json(
        "DELETE",
        base_url,
        f"/v1/memories/{user_id}",
        api_key=api_key,
        timeout=15,
    )


def eval_gate(base_url: str, *, top_k: int = 5, api_key: str | None = None) -> dict[str, Any]:
    """在管理台手动跑离线检索门禁（不花 token）。"""
    return _request_json(
        "POST",
        base_url,
        "/v1/admin/eval-gate",
        api_key=api_key,
        params={"top_k": top_k},
        timeout=120,
    )
