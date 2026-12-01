"""健康检查：把"系统到底能不能干活"变成一个可编程的接口。

区别两个概念（这是运维常识，也是面试常问）：
- **liveness（存活）**：进程活着吗？/health —— 永远 200，只用于容器重启判断。
- **readiness（就绪）**：依赖都通吗？/health/ready —— 数据库不通就返回 503，
  让负载均衡把流量摘走，而不是让用户看到 500。

M0 阶段只检查数据库（向量表在 M1 建）；M4 之后会加入 checkpointer 表连通性。
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg
from sqlalchemy.engine import make_url


@dataclass(frozen=True)
class DbHealth:
    ok: bool
    detail: str
    pgvector_version: str | None = None


def check_database(database_url: str, *, timeout: int = 2) -> DbHealth:
    """用最轻量的方式探测数据库，并顺带确认 pgvector 扩展装好了。

    注意：这里不引入连接池——健康检查是"低频、要快、失败要能降级"的场景，
    每次新建连接（2 秒超时）比维护一个池更简单。真正的业务查询会走连接池。
    """
    # 把 SQLAlchemy 风格 URL（postgresql+psycopg://）转成 psycopg 能吃的 DSN
    url = make_url(database_url).set(drivername="postgresql")
    dsn = url.render_as_string(hide_password=False)

    try:
        with psycopg.connect(dsn, connect_timeout=timeout) as conn, conn.cursor() as cur:
            cur.execute("select current_database(), version()")
            db_name, version = cur.fetchone()
            cur.execute("select extversion from pg_extension where extname = 'vector'")
            row = cur.fetchone()
            pgvector = row[0] if row else None
    except psycopg.Error as exc:
        return DbHealth(False, f"连接失败: {str(exc).strip()[:200]}")

    short_version = " ".join(version.split()[:2])  # e.g. "PostgreSQL 17.2"
    detail = f"{db_name} / {short_version}"
    if pgvector is None:
        return DbHealth(False, f"{detail}，但缺少 pgvector 扩展", None)
    return DbHealth(True, detail, pgvector)
