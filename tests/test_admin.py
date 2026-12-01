"""管理台测试（离线）：文档管理 / 记忆清空 / 工单状态 / 评估门禁 / Streamlit 启动。"""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_documents_list_and_delete(monkeypatch) -> None:
    from app.api import routes

    class FakeStore:
        def list_sources(self):
            return [
                {"source": "data/fixtures/sample_kb/a.md", "chunks": 2},
                {"source": "data/fixtures/sample_kb/b.pdf", "chunks": 1},
            ]

        def delete_by_source(self, source: str) -> int:
            return 2 if source.endswith("a.md") else 0

    monkeypatch.setattr(routes, "get_store", lambda: FakeStore())

    resp = client.get("/v1/documents")
    assert resp.status_code == 200
    assert len(resp.json()) == 2

    resp = client.delete("/v1/documents", params={"source": "data/fixtures/sample_kb/a.md"})
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 2


def test_clear_memories(monkeypatch) -> None:
    from app.api import routes

    monkeypatch.setattr(routes, "get_memory_store", lambda: SimpleNamespace(clear=lambda uid: 3))

    resp = client.delete("/v1/memories/u-admin-test")
    assert resp.status_code == 200
    assert resp.json() == {"user_id": "u-admin-test", "deleted": 3}


def test_update_ticket_status(monkeypatch) -> None:
    from app.agent.business import BusinessBackend, Ticket
    from app.api import routes

    backend = BusinessBackend(
        tickets=[
            Ticket(
                ticket_id="T-1",
                order_id="A123",
                issue="外壳划痕",
                priority="medium",
                status="待客服处理",
                created_at="2026-12-01T00:00:00+00:00",
            )
        ]
    )
    monkeypatch.setattr(routes, "get_backend", lambda: backend)

    resp = client.patch("/v1/tickets/T-1", json={"status": "处理中"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "处理中"

    resp = client.patch("/v1/tickets/NOPE", json={"status": "处理中"})
    assert resp.status_code == 404


def test_eval_gate_endpoint() -> None:
    resp = client.post("/v1/admin/eval-gate")
    assert resp.status_code == 200
    body = resp.json()
    assert body["failures"] == []
    assert body["metrics"]["retrieval_hit"] >= 0.9


def test_admin_app_runs() -> None:
    import pytest

    pytest.importorskip("streamlit", reason="需要 uv sync --extra ui")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parent.parent / "frontend" / "admin_app.py"
    app = AppTest.from_file(str(script), default_timeout=60)
    app.run()

    assert not app.exception, app.exception
