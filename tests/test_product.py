"""M6 测试：SSE 解析、运行指标、评估门禁、轻量鉴权（全部离线）。"""

from __future__ import annotations

from app.metrics import ServiceMetrics, TokenUsage, UsageCollector


# ======================================================================
# SSE 解析（前端客户端）
# ======================================================================
def test_parse_sse_lines() -> None:
    from app.frontend_client import parse_sse_lines

    lines = [
        "event: thread\n",
        'data: {"event": "thread", "thread_id": "t1"}\n',
        "\n",
        "event: token\n",
        'data: {"event": "token", "text": "你", "node": "agent"}\n',
        "\n",
        "event: done\n",
        'data: {"event": "done", "answer": "你好", "trace": {"a": 1}}\n',
        "\n",
    ]
    events = list(parse_sse_lines(lines))
    assert [event["event"] for event in events] == ["thread", "token", "done"]
    assert events[1]["text"] == "你"
    assert events[2]["answer"] == "你好"


def test_parse_sse_lines_multiline_and_malformed() -> None:
    from app.frontend_client import parse_sse_lines

    lines = [
        "event: error\n",
        "data: {not-json\n",
        "\n",
        "event: token\n",
        "data: hello\n",
        "data: world\n",
        "\n",
    ]
    events = list(parse_sse_lines(lines))
    assert events[0]["event"] == "error"
    assert "raw" in events[0]
    # 多行 data 用换行拼接，非 JSON 放进 raw
    assert events[1]["raw"] == "hello\nworld"


def test_api_client_headers_includes_key() -> None:
    from app.frontend_client import _headers

    assert "X-API-Key" not in _headers()
    assert _headers("secret")["X-API-Key"] == "secret"


# ======================================================================
# 运行指标
# ======================================================================
def test_metrics_snapshot_percentiles() -> None:
    metrics = ServiceMetrics(window=10)
    for latency in (100, 200, 300, 400, 1000):
        metrics.record(latency_ms=latency, status="completed", route="knowledge")

    snapshot = metrics.snapshot()
    assert snapshot["requests"] == 5
    assert snapshot["latency_ms"]["p50"] == 300
    assert snapshot["latency_ms"]["p95"] == 1000
    assert snapshot["routes"] == {"knowledge": 5}


def test_metrics_counts_tokens_and_status() -> None:
    metrics = ServiceMetrics()
    metrics.record(
        latency_ms=50,
        status="interrupted",
        route="action",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=20, llm_calls=1),
    )
    snapshot = metrics.snapshot()
    assert snapshot["interrupted"] == 1
    assert snapshot["tokens"]["total"] == 30
    assert snapshot["tokens"]["avg_per_request"] == 30.0


def test_usage_collector_extracts_metadata() -> None:
    class _Message:
        usage_metadata = {"input_tokens": 7, "output_tokens": 3}

    class _Generation:
        message = _Message()

    class _Response:
        generations = [[_Generation()]]

    collector = UsageCollector()
    collector.on_llm_end(_Response())
    assert collector.usage.prompt_tokens == 7
    assert collector.usage.completion_tokens == 3
    assert collector.usage.total_tokens == 10
    assert collector.usage.llm_calls == 1


# ======================================================================
# 离线评估门禁
# ======================================================================
def test_eval_gate_meets_thresholds(offline_settings) -> None:
    from app.scripts.eval_gate import THRESHOLDS, run_gate

    result = run_gate(offline_settings)
    assert result["cases"] == 46  # 50 题里去掉 4 道不可回答
    assert result["failures"] == []
    for key, threshold in THRESHOLDS.items():
        assert result["metrics"][key] >= threshold


# ======================================================================
# Streamlit 入口：不能遮挡 app 包名（回归：frontend/app.py 会让 import 自己）
# ======================================================================
def test_frontend_entry_does_not_shadow_app_package() -> None:
    """模拟 streamlit 把脚本目录插到 sys.path[0]，确认 import app 仍指向 src/app。"""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    code = (
        "import sys; sys.path.insert(0, 'frontend'); "
        "import app; "
        "from app import frontend_client; "
        "print(app.__file__); "
        "print(frontend_client.__name__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert "src/app/__init__.py" in lines[0], lines[0]
    assert lines[-1] == "app.frontend_client"


def test_streamlit_entry_runs_without_exception() -> None:
    """AppTest 真正执行 Streamlit 脚本（比只 curl 首页更严格）。"""
    import pytest

    pytest.importorskip("streamlit", reason="需要 uv sync --extra ui")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    script = Path(__file__).resolve().parent.parent / "frontend" / "streamlit_app.py"
    app = AppTest.from_file(str(script), default_timeout=60)
    app.run()

    assert not app.exception, app.exception
