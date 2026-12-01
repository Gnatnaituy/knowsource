# 所有命令都用 uv run，保证用的是项目虚拟环境里的解释器和依赖。
# `make` 不带参数会打印帮助。
.DEFAULT_GOAL := help
.PHONY: help sync smoke api db-up db-down db-reset db-logs db-psql test lint fmt check

help:  ## 显示所有命令
	@echo "企业知识库 Agent 工作台 —— 常用命令"
	@echo ""
	@echo "  make sync       安装 / 同步依赖（uv sync）"
	@echo "  make smoke      冒烟测试：环境 + 配置 + 连通性 + trace"
	@echo "  make api        启动 FastAPI（http://127.0.0.1:8000/docs）"
	@echo ""
	@echo "  make db-up      启动 Postgres + pgvector（端口 5434）"
	@echo "  make db-down    停止数据库（保留数据）"
	@echo "  make db-reset   删库重来（会清空所有数据！）"
	@echo "  make db-logs    看数据库日志"
	@echo "  make db-psql    进 psql 手查表（学习检索原理必备）"
	@echo ""
	@echo "  make test       跑单元测试（离线，不调外部 API）"
	@echo "  make lint       代码检查"
	@echo "  make fmt        自动格式化"
	@echo "  make check      lint + test，提交前跑一遍"

sync:
	uv sync

smoke:
	uv run python -m app.scripts.smoke

api:
	uv run uvicorn app.main:app --reload --port 8000

db-up:
	docker compose up -d --wait db
	@echo "数据库就绪：postgresql://ai:ai@localhost:5434/ai_demo"

db-down:
	docker compose down

db-reset:
	docker compose down -v
	docker compose up -d --wait db
	@echo "数据库已重置（所有向量数据已清空）"

db-logs:
	docker compose logs -f db

db-psql:
	docker compose exec db psql -U ai -d ai_demo

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests
	uv run ruff check --fix src tests

check: lint test
