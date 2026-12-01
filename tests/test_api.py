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
    # 明文密钥只会出现在 config 快照里，且必须是打码后的
    assert body["config"]["llm"]["api_key"] == ""
    assert body["config"]["embedding"]["api_key"] == ""


def test_ready_reports_db_status() -> None:
    # 有没有起数据库都应该返回结构化结果：200=就绪，503=未就绪
    resp = client.get("/health/ready")
    assert resp.status_code in (200, 503)
    body = resp.json()
    assert "database" in body
    assert body["status"] in ("ready", "not_ready")
