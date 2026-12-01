# 所有命令都用 uv run，保证用的是项目虚拟环境里的解释器和依赖。
# `make` 不带参数会打印帮助。
.DEFAULT_GOAL := help
.PHONY: help sync smoke api chat chat-graph ui admin ci ingest test test-all ingest-raw ingest-offline ask retrieve stats eval eval-full eval-hard eval-push eval-sync eval-memory db-up db-down db-reset db-logs db-psql test lint fmt check

help:  ## 显示所有命令
	@echo "知源 · KnowSource —— 企业知识库 Agent 工作台 / 常用命令"
	@echo ""
	@echo "  make sync       安装 / 同步依赖（uv sync）"
	@echo "  make smoke      冒烟测试：环境 + 配置 + 连通性 + trace"
	@echo "  make api        启动 FastAPI（http://127.0.0.1:8000/docs）"
	@echo "  make ui         启动 Streamlit 前端（http://127.0.0.1:8501）"
	@echo "  make admin      启动 Streamlit 管理台（http://127.0.0.1:8502）"
	@echo ""
	@echo "  make ingest         摄取样例知识库（data/fixtures/sample_kb）"
	@echo "  make ingest-raw     摄取你自己的文档（data/raw）"
	@echo "  make ingest-offline 离线摄取（假向量，写入 kb_offline，不需要 Key）"
	@echo "  make chat Q=\"问题\"  智能客服 Agent（M3：模型自主决定调工具）"
	@echo "  make chat-graph      图工作流客服（M4：检索/评分/审批/断点续跑）"
	@echo "  make ask Q=\"问题\"  基于知识库问答"
	@echo "  make retrieve Q=\"问题\"  只看检索结果（不花 token）"
	@echo "  make stats          查看知识库统计"
	@echo "  make eval          快速评估（10 题 × 3 种检索策略，约 1 分钟）"
	@echo "  make eval-full     全量评估（50 题 × 3 种策略）"
	@echo "  make eval-hard     困难子集评估（12 题，看策略区分度）"
	@echo "  make eval-push     全量评估并推送实验到 LangSmith"
	@echo "  make eval-sync     只同步评估集到 LangSmith"
	@echo "  make eval-memory   记忆效果评估（画像召回/偏好遵循/用户隔离）"
	@echo "  make eval-gate     离线检索门禁（CI 用，不花 token）"
	@echo "  make ci            lint + test + 门禁，提交前跑一遍"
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

ui:
	uv run --extra ui streamlit run frontend/streamlit_app.py --server.port 8501

admin:
	uv run --extra ui streamlit run frontend/admin_app.py --server.port 8502

chat:
	uv run python -m app.scripts.chat

chat-graph:
	uv run python -m app.scripts.graph_chat

ingest:
	uv run python -m app.scripts.ingest data/fixtures/sample_kb

ingest-raw:
	uv run python -m app.scripts.ingest data/raw

ingest-offline:
	uv run python -m app.scripts.ingest data/fixtures/sample_kb --offline

ask:
	@if [ -z "$(Q)" ]; then echo '用法: make ask Q="退款几天到账"'; exit 1; fi
	uv run python -m app.scripts.ask "$(Q)"

retrieve:
	@if [ -z "$(Q)" ]; then echo '用法: make retrieve Q="退款几天到账"'; exit 1; fi
	uv run python -m app.scripts.ask "$(Q)" --retrieve

stats:
	uv run python -m app.scripts.ask --stats

eval:
	uv run python -m app.scripts.eval

eval-full:
	uv run python -m app.scripts.eval --limit 0

eval-hard:
	uv run python -m app.scripts.eval --path data/eval/qa_hard.jsonl --limit 0

eval-push:
	uv run python -m app.scripts.eval --limit 0 --push

eval-gate:
	uv run python -m app.scripts.eval_gate

eval-memory:
	uv run python -m app.scripts.eval_memory

eval-sync:
	uv run python -m app.scripts.eval --sync-only --limit 0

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

test-all:
	uv run --extra ui pytest -q

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests
	uv run ruff check --fix src tests

check: lint test

ci: lint test-all eval-gate
