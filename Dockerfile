# KnowSource 运行镜像：同一个镜像跑 API（uvicorn）和 UI（Streamlit）。
# 依赖用 uv 从锁文件安装，保证和本地/CI 一致。
#
# 国内服务器访问 Docker Hub 可能超时，可以用镜像地址覆盖：
#   docker build --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.12-slim .
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# numpy / pandas 的 manylinux wheel 依赖 libgomp；slim 镜像里没有。
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# 先装依赖（利用层缓存），再复制源码装项目本身。
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --extra ui --no-dev --no-install-project

COPY src ./src
COPY frontend ./frontend
COPY data ./data
COPY infra ./infra
RUN uv sync --frozen --extra ui --no-dev

EXPOSE 8000 8501

# 默认起 API；UI 在 compose 里覆盖 command。
CMD ["/app/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
