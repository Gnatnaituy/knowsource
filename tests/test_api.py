"""API 层测试：健康检查必须无条件可用（不因为 DB/Key 缺失而 500）。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"]
    assert body["version"]


def test_health_always_ok() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    checks = body["checks"]
    assert {"llm", "embedding", "rerank", "langsmith"} <= set(checks)
    # config 快照里的密钥只允许为空或打码形式，绝不能是明文
    for key in ("llm", "embedding"):
        value = body["config"][key]["api_key"]
        assert value == "" or "****" in value
        assert not value.startswith("sk-") or "****" in value


def test_query_maps_config_error_to_503(monkeypatch) -> None:
    """没配 Key 时应该返回 503 + 可读错误，而不是 500 堆栈。"""
    from app.api import routes
    from app.errors import ConfigurationError

    def boom(*args, **kwargs):
        raise ConfigurationError("未配置 DEEPSEEK_API_KEY", hint="在 .env 填写")

    monkeypatch.setattr(routes, "answer", boom)
    # query() 会先求值 store=get_store()，再调 answer（参数求值先于函数体）。
    # 不隔离 store 的话，本机有 .env/DB 能过，CI 上会先抛 embedding 配置错误，
    # 把这里要验证的 DEEPSEEK_API_KEY 错误盖掉。
    monkeypatch.setattr(routes, "get_store", lambda: None)
    resp = client.post("/v1/query", json={"question": "退款几天到账"})
    assert resp.status_code == 503
    assert "DEEPSEEK_API_KEY" in resp.json()["detail"]


def test_ingest_rejects_path_outside_data_dir() -> None:
    """防止路径穿越：/v1/ingest 只允许 data/ 目录。"""
    resp = client.post("/v1/ingest", json={"path": "../pyproject.toml"})
    assert resp.status_code == 400


def test_query_validates_empty_question() -> None:
    resp = client.post("/v1/query", json={"question": ""})
    assert resp.status_code == 422


def test_ready_reports_db_status() -> None:
    # 有没有起数据库都应该返回结构化结果：200=就绪，503=未就绪
    resp = client.get("/health/ready")
    assert resp.status_code in (200, 503)
    body = resp.json()
    assert "database" in body
    assert body["status"] in ("ready", "not_ready")


def test_chat_endpoint_maps_interrupted_result(monkeypatch) -> None:
    """API 层要把服务的 TurnResult 正确映射成响应（含 pending_actions）。"""
    from types import SimpleNamespace

    from app.api import routes
    from app.graph.service import PendingAction, TurnResult

    fake_result = TurnResult(
        thread_id="t1",
        status="interrupted",
        answer="",
        pending_actions=[
            PendingAction(
                name="create_ticket",
                arguments={"order_id": "A123"},
                description="需要审批",
                allowed_decisions=["approve", "reject"],
            )
        ],
        steps=["route:action"],
        retrieved=[],
        citation_ok=None,
        latency_ms=42,
    )
    fake = SimpleNamespace(start=lambda message, thread_id=None, user_id="demo-user": fake_result)
    monkeypatch.setattr(routes, "get_chat_service", lambda: fake)

    resp = client.post("/v1/chat", json={"message": "帮我建工单", "thread_id": "t1"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "interrupted"
    assert body["pending_actions"][0]["name"] == "create_ticket"
    assert body["steps"] == ["route:action"]


def test_get_chat_service_returns_service(monkeypatch) -> None:
    """回归测试：get_chat_service 必须真的构造 ChatService（而不是把 Settings 当 graph 传进去）。"""
    from app.api import routes
    from app.graph import build
    from app.graph.service import ChatService

    monkeypatch.setattr(build, "get_workflow", lambda: object())
    routes.get_chat_service.cache_clear()
    try:
        service = routes.get_chat_service()
        assert isinstance(service, ChatService)
    finally:
        routes.get_chat_service.cache_clear()


def test_metrics_endpoint() -> None:
    resp = client.get("/v1/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert {"requests", "latency_ms", "tokens", "routes"} <= set(body)
    assert "p95" in body["latency_ms"]


def test_chat_requires_api_key_when_configured(monkeypatch) -> None:
    """配置了 API_ACCESS_KEY 后，写接口必须带正确的 X-API-Key。"""
    from types import SimpleNamespace

    from app.api import routes
    from app.config import Settings
    from app.graph.service import TurnResult

    settings = Settings(_env_file=None, api_access_key="secret-key")  # type: ignore[call-arg]
    monkeypatch.setattr(routes, "get_settings", lambda: settings)

    # 不带 key → 401
    resp = client.post("/v1/chat", json={"message": "你好"})
    assert resp.status_code == 401

    # 带正确 key → 通过鉴权
    fake = SimpleNamespace(
        start=lambda message, thread_id=None, user_id="demo-user": TurnResult(
            thread_id="t1", status="completed", answer="ok", latency_ms=1
        )
    )
    monkeypatch.setattr(routes, "get_chat_service", lambda: fake)
    resp = client.post("/v1/chat", json={"message": "你好"}, headers={"X-API-Key": "secret-key"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "ok"
