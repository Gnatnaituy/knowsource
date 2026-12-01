"""M0 冒烟测试：一条命令回答"我的环境到底能不能跑？"

它做的事，正好对应 M0 的全部目标：
1. 打印 Python / 关键包版本（版本不匹配是最常见的翻车原因）；
2. 打印配置快照（密钥打码），一眼看出哪个 Key 没填；
3. **不花一分钱**演示一次 LangChain 调用链的 trace（ConsoleCallbackHandler）——
   这是理解 LangSmith 的前置知识：一次 invoke 内部到底有多少个 run；
4. 对已配置的真实服务做连通性测试：DeepSeek 对话 / Qwen embedding / Qwen rerank / Postgres；
5. 给出下一步提示。

用法：
    make smoke                       # 有 Key 就测真实服务，没 Key 自动跳过
    uv run python -m app.scripts.smoke --offline   # 强制离线，不调任何外部 API
"""

from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys
import time
from dataclasses import dataclass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app import __version__
from app.config import Settings, get_settings
from app.health import check_database
from app.observability import bootstrap_langsmith
from app.tracers import PrettyTraceHandler

console = Console()


@dataclass
class Check:
    name: str
    status: str  # ok | fail | skip
    detail: str


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "未安装"


def print_header(settings: Settings) -> None:
    console.print(
        Panel.fit(
            f"[bold]企业知识库 Agent 工作台[/bold] v{__version__}  ·  M0 冒烟测试\n"
            f"Python {platform.python_version()}  ·  {platform.system()} {platform.machine()}"
            f"  ·  APP_ENV={settings.app_env}",
            border_style="cyan",
        )
    )


def print_versions() -> None:
    table = Table(title="依赖版本", show_header=True, header_style="bold magenta")
    table.add_column("包")
    table.add_column("版本")
    for name in (
        "langchain",
        "langchain-core",
        "langgraph",
        "langsmith",
        "langchain-deepseek",
        "langchain-openai",
        "langchain-postgres",
        "fastapi",
        "pydantic-settings",
    ):
        table.add_row(name, _pkg_version(name))
    console.print(table)


def print_config(settings: Settings, langsmith_enabled: bool) -> None:
    snap = settings.snapshot()
    table = Table(title="配置自检（密钥已打码）", show_header=True, header_style="bold magenta")
    table.add_column("组件")
    table.add_column("提供方 / 模型")
    table.add_column("是否可用")
    table.add_column("Key")

    def mark(ok: bool) -> str:
        return "[green]✓ 可用[/green]" if ok else "[yellow]— 未配置[/yellow]"

    table.add_row(
        "LLM",
        f"{snap['llm']['provider']} / {snap['llm']['model']}",
        mark(snap["llm"]["configured"]),
        snap["llm"]["api_key"] or "-",
    )
    table.add_row(
        "Embedding",
        f"{snap['embedding']['provider']} / {snap['embedding']['model']} "
        f"({snap['embedding']['dim']}维)",
        mark(snap["embedding"]["configured"]),
        snap["embedding"]["api_key"] or "-",
    )
    table.add_row(
        "Rerank",
        f"dashscope / {snap['rerank']['model']}",
        mark(snap["rerank"]["configured"]),
        snap["embedding"]["api_key"] or "-",
    )
    table.add_row(
        "LangSmith",
        f"project={snap['langsmith']['project']}",
        "[green]✓ 追踪开启[/green]" if langsmith_enabled else "[yellow]— 未开启[/yellow]",
        snap["langsmith"]["api_key"] or "-",
    )
    table.add_row("Database", snap["database"]["url"], "—", "-")
    console.print(table)


def demo_local_trace(settings: Settings) -> None:
    """用假模型演示一次完整调用链，并打印 run 树。

    这里刻意用了 3 个组件组成 chain：Prompt -> Model -> OutputParser。
    你会看到 ConsoleCallbackHandler 把每一层都打印出来；在 LangSmith 网页上，
    这 3 层就是 3 个嵌套的 run —— 理解了这个结构，后面看 trace 就不会迷路。
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    if settings.llm_provider == "fake" or not settings.llm_configured():
        # 没配 Key 时自动降级到假模型：M0 的目标是"看到链路"，不是"必须花 token"
        model = _fake_model(settings)
        mode = (
            "离线假模型"
            if settings.llm_provider == "fake"
            else "离线假模型（未配置 Key，自动降级）"
        )
    else:
        from app.llm import get_chat_model

        model = get_chat_model(settings)
        mode = f"真实模型 {settings.deepseek_model}"

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "你是一个学习助手，回答控制在 30 字以内。"),
            ("human", "{question}"),
        ]
    )
    chain = prompt | model | StrOutputParser()

    console.rule(f"[bold]① 本地调用链 trace（{mode}）[/bold]")
    started = time.perf_counter()
    answer = chain.invoke(
        {"question": "用一句话解释什么是 RAG"},
        config={"callbacks": [PrettyTraceHandler()]},  # 不需要任何 Key，就能看到 run 树
    )
    elapsed = (time.perf_counter() - started) * 1000
    console.print(f"\n[green]回答[/green]（{elapsed:.0f} ms）：{answer}\n")


def demo_live_llm(settings: Settings) -> Check:
    from app.errors import AppError
    from app.llm import get_chat_model

    try:
        model = get_chat_model(settings, temperature=0)
        started = time.perf_counter()
        msg = model.invoke("用一句话解释什么是 RAG（检索增强生成）。")
        elapsed = (time.perf_counter() - started) * 1000
        usage = msg.usage_metadata or {}
        detail = f"{msg.content[:80]}"
        if usage:
            detail += f" | tokens: in={usage.get('input_tokens')} out={usage.get('output_tokens')}"
        return Check("DeepSeek 对话", "ok", f"{detail} ({elapsed:.0f} ms)")
    except AppError as exc:
        return Check("DeepSeek 对话", "fail", str(exc))
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本要兜住一切，否则看不到后续检查
        return Check("DeepSeek 对话", "fail", f"{type(exc).__name__}: {exc}")


def demo_live_embedding(settings: Settings) -> Check:
    from app.embeddings import get_embeddings

    try:
        embeddings = get_embeddings(settings)
        started = time.perf_counter()
        vec = embeddings.embed_query("企业知识库问答系统")
        elapsed = (time.perf_counter() - started) * 1000
        head = ", ".join(f"{v:.4f}" for v in vec[:3])
        return Check(
            "Qwen Embedding",
            "ok",
            f"维度={len(vec)}，前 3 维=[{head}, ...] ({elapsed:.0f} ms)",
        )
    except Exception as exc:  # noqa: BLE001
        return Check("Qwen Embedding", "fail", f"{type(exc).__name__}: {exc}")


def demo_live_rerank(settings: Settings) -> Check:
    from app.rerank import get_reranker

    reranker = get_reranker(settings)
    if reranker is None:
        return Check("Qwen Rerank", "skip", "未配置 DASHSCOPE_API_KEY")

    docs = [
        "用户购买商品后 7 天内可申请无理由退款，退款将在 3 个工作日内到账。",
        "公司年会定于 12 月 20 日举行，请各部门准备节目。",
        "开具增值税专用发票需要在订单完成后 30 天内提交申请。",
        "本系统的知识库支持 PDF、Word、Markdown 三种格式的文档导入。",
    ]
    try:
        started = time.perf_counter()
        hits = reranker.rerank("退款多久能到账？", docs, top_n=3)
        elapsed = (time.perf_counter() - started) * 1000
        top = hits[0] if hits else None
        if top is None:
            return Check("Qwen Rerank", "fail", "接口返回为空")
        return Check(
            "Qwen Rerank",
            "ok",
            f"最高分 {top.score:.4f} → 片段: {docs[top.index][:30]}... ({elapsed:.0f} ms)",
        )
    except Exception as exc:  # noqa: BLE001
        return Check("Qwen Rerank", "fail", f"{type(exc).__name__}: {exc}")


def demo_langsmith(settings: Settings, status) -> Check:
    """真实访问一次 LangSmith API，确认 Key / 区域端点 / 项目权限都对。

    只设置 LANGSMITH_TRACING=true 是不够的：SDK 上报失败是**后台静默**的
    （只打一行日志），你很可能以为 trace 在，其实全丢了。
    所以这里主动查一次项目列表，把问题暴露在启动阶段。
    """
    if not status.enabled:
        return Check("LangSmith 上报", "skip", status.reason)

    from langsmith import Client

    try:
        client = Client(
            api_key=settings.langsmith_api_key.get_secret_value(),
            api_url=settings.langsmith_endpoint or None,
        )
        list(client.list_projects(limit=1))
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        if "403" in text:
            hint = "→ Key 的区域与端点不匹配：US / EU / APAC 三套端点，设置 LANGSMITH_ENDPOINT"
        elif "401" in text:
            hint = "→ Key 无效或已删除，请重新生成"
        else:
            hint = ""
        return Check("LangSmith 上报", "fail", f"{type(exc).__name__}: {text[:150]} {hint}")

    return Check("LangSmith 上报", "ok", f"项目 {status.project} 可访问")


def demo_database(settings: Settings) -> Check:
    db = check_database(settings.database_url)
    if db.ok:
        return Check("Postgres", "ok", f"{db.detail} | pgvector {db.pgvector_version}")
    return Check("Postgres", "fail", db.detail)


def print_checks(checks: list[Check]) -> None:
    table = Table(title="② 真实服务连通性", show_header=True, header_style="bold magenta")
    table.add_column("检查项")
    table.add_column("结果")
    table.add_column("详情", overflow="fold")
    style = {
        "ok": "[green]✓ ok[/green]",
        "fail": "[red]✗ fail[/red]",
        "skip": "[yellow]— skip[/yellow]",
    }
    for c in checks:
        table.add_row(c.name, style.get(c.status, c.status), c.detail)
    console.print(table)


def print_summary(checks: list[Check], langsmith_enabled: bool) -> int:
    failed = [c for c in checks if c.status == "fail"]
    skipped = [c for c in checks if c.status == "skip"]

    if failed:
        names = ", ".join(c.name for c in failed)
        console.print(f"\n[red bold]✗ {len(failed)} 项失败[/]: {names}")
        console.print(
            "[dim]排查顺序：先看 .env 的 Key 是否填对，"
            "再确认网络能访问 api.deepseek.com / dashscope.aliyuncs.com[/dim]"
        )
    else:
        console.print("\n[green bold]✓ 已配置的服务全部连通[/]")

    if skipped:
        console.print(
            f"[yellow]跳过 {len(skipped)} 项[/yellow]（未配置 Key，可先填 .env 或用离线模式学习）"
        )

    console.print("\n[bold]下一步[/bold]")
    console.print(
        "  1. 把 .env.example 复制成 .env 并填入 "
        "DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / LANGSMITH_API_KEY"
    )
    console.print("  2. make db-up    # 起 Postgres + pgvector")
    console.print("  3. make api      # 打开 http://127.0.0.1:8000/docs 看 /health")
    console.print("  4. 去 LangSmith 网页确认刚才的调用已经出现在项目里")
    console.print("  5. 跑通后告诉我，进入 [bold cyan]M1：文档摄取与最小可用 RAG[/bold cyan]")

    return 1 if failed else 0


def _fake_model(settings: Settings):
    from app.llm import get_chat_model

    fake_settings = settings.model_copy(update={"llm_provider": "fake"})
    return get_chat_model(fake_settings)


def main() -> int:
    parser = argparse.ArgumentParser(description="M0 冒烟测试")
    parser.add_argument("--offline", action="store_true", help="不调用任何真实外部 API")
    args = parser.parse_args()

    settings = get_settings()
    print_header(settings)
    print_versions()

    langsmith_status = bootstrap_langsmith(settings)
    print_config(settings, langsmith_status.enabled)

    # ① 本地 trace 演示：即使没有 Key 也要能看到调用链长什么样
    try:
        demo_local_trace(settings)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]本地链路演示失败: {type(exc).__name__}: {exc}[/red]")

    # ② 真实连通性检查
    checks: list[Check] = [demo_database(settings)]

    if args.offline:
        checks += [
            Check("DeepSeek 对话", "skip", "--offline 跳过"),
            Check("Qwen Embedding", "skip", "--offline 跳过"),
            Check("Qwen Rerank", "skip", "--offline 跳过"),
            Check("LangSmith 上报", "skip", "--offline 跳过"),
        ]
    else:
        checks.append(
            demo_live_llm(settings)
            if settings.llm_configured()
            else Check("DeepSeek 对话", "skip", "未配置 DEEPSEEK_API_KEY")
        )
        checks.append(
            demo_live_embedding(settings)
            if settings.embedding_configured()
            else Check("Qwen Embedding", "skip", "未配置 DASHSCOPE_API_KEY")
        )
        checks.append(demo_live_rerank(settings))
        checks.append(demo_langsmith(settings, langsmith_status))

    print_checks(checks)

    if langsmith_status.enabled:
        console.print(
            f"\n[cyan]LangSmith 已开启[/cyan]：刚才的调用已上报到项目 "
            f"[bold]{langsmith_status.project}[/bold]，去网页上找 trace。"
        )
    else:
        console.print(f"\n[yellow]LangSmith 未开启[/yellow]：{langsmith_status.reason}")

    return print_summary(checks, langsmith_status.enabled)


if __name__ == "__main__":
    sys.exit(main())
