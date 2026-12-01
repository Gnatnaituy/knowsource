"""knowsource（知源）: 企业知识库 Agent 工作台.

这个包的结构是刻意按 "配置 -> 模型接入 -> 业务能力 -> 编排 -> 接口" 分层设计的，
每一层都只依赖上一层，方便你逐个知识点拆开学习：

    app/config.py        环境变量与配置（唯一入口）
    app/observability.py LangSmith 接入（可观测性）
    app/llm.py           LLM 工厂（DeepSeek / 离线假模型）
    app/embeddings.py    Embedding 工厂（Qwen / 离线假向量）
    app/rerank.py        重排序（Qwen gte-rerank，非 OpenAI 协议，单独适配）
    app/rag/             M1 起：文档摄取 + 检索（RAG 全链路）
    app/agent/           M3 起：工具 + Agent
    app/graph/           M4 起：LangGraph 状态机
    app/api/             M0 起：FastAPI 路由
    app/scripts/         命令行脚本（冒烟测试、摄取、评测）
"""

from pathlib import Path

from dotenv import load_dotenv

__version__ = "0.1.0"

# 仓库根目录：app/__init__.py -> app -> src -> <repo root>
ROOT_DIR = Path(__file__).resolve().parents[2]

# 关键顺序问题：LangSmith / LangChain 是从 os.environ 读取配置的，
# 所以 .env 必须在任何 langchain / langsmith 模块读取配置之前加载。
# 这里放在包初始化时执行，保证 `python -m app.xxx` 和 `uvicorn app.main:app`
# 都会先走到这一行。override=False 表示"真实 shell 环境变量优先于 .env"，
# 这样 CI 里注入的变量不会被 .env 覆盖。
load_dotenv(ROOT_DIR / ".env", override=False)
