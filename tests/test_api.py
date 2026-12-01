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
