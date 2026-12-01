"""图节点：每个节点都是"读状态 → 返回增量"的纯函数式步骤。

=== 节点设计原则 ===

1. **节点只做一件事**：route 只分类，retrieve 只检索，grade 只评分。
   节点越单一，出错时越容易定位、测试越容易写。
2. **依赖从外面注入**（settings/store/router/grader/rewriter）：
   生产用真实 LLM 和数据库，测试注入假函数，节点代码本身不用改。
3. **副作用集中管理**：本图里唯一会改变外部世界的动作是 create_ticket，
   它被 HITL 中间件拦截在 agent 子图里，必须审批后才执行。
4. **步骤写进 steps**：`["route:knowledge", "retrieve:5", "grade:relevant", ...]`
   这条轨迹是可观测性的雏形——不用看 trace 也知道图走了哪条路径。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import BaseMessage, RemoveMessage, SystemMessage

from app.config import Settings
from app.graph.routing import GradeDecision, RouteDecision
from app.graph.state import ChatState, last_ai_text, last_human_text
from app.memory.store import MemoryStore
from app.rag.pipeline import retrieve
from app.rag.prompts import extract_citations
from app.rag.store import KnowledgeStore

RouterFn = Callable[[list[BaseMessage]], RouteDecision]
GraderFn = Callable[[str, list[dict[str, Any]]], GradeDecision]
RewriterFn = Callable[[str], str]
SummarizerFn = Callable[[str, list[BaseMessage]], str]


def route_node(state: ChatState, *, router: RouterFn) -> dict:
    messages = state.get("messages") or []
    question = last_human_text(messages)
    decision = router(messages)
    return {
        "route": decision.route,
        "search_query": question,
        "steps": [f"route:{decision.route}"],
    }


def retrieve_node(
    state: ChatState,
    *,
    settings: Settings,
    store: KnowledgeStore | None = None,
) -> dict:
    query = state.get("search_query") or last_human_text(state.get("messages") or [])
    hits = retrieve(query, settings=settings, store=store)
    # 只保留必要字段：checkpoint 会把状态写进数据库，越大越慢
    retrieved = [
        {
            "text": hit.text,
            "source": hit.source,
            "title": hit.title,
            "page": hit.page,
            "chunk_index": hit.chunk_index,
            "score": hit.score,
        }
        for hit in hits
    ]
    return {"retrieved": retrieved, "steps": [f"retrieve:{len(retrieved)}"]}


def grade_node(state: ChatState, *, grader: GraderFn) -> dict:
    documents = state.get("retrieved") or []
    question = state.get("search_query") or last_human_text(state.get("messages") or [])
    if not documents:
        return {"grade_ok": False, "steps": ["grade:empty"]}

    decision = grader(question, documents)
    return {
        "grade_ok": decision.relevant,
        "steps": [f"grade:{'relevant' if decision.relevant else 'irrelevant'}"],
    }


def rewrite_node(state: ChatState, *, rewriter: RewriterFn) -> dict:
    question = state.get("search_query") or last_human_text(state.get("messages") or [])
    new_query = rewriter(question)
    return {
        "search_query": new_query,
        "attempts": int(state.get("attempts", 0)) + 1,
        "steps": ["rewrite"],
    }


def load_memory_node(state: ChatState, *, memory: MemoryStore) -> dict:
    """按用户 + 当前问题召回长期记忆（偏好/画像/稳定事实）。"""
    user_id = state.get("user_id") or ""
    if not user_id:
        return {"memories": [], "steps": ["memory:skip"]}

    question = state.get("search_query") or last_human_text(state.get("messages") or [])
    items = memory.recall(user_id, query=question)
    return {
        "memories": [
            {
                "key": item.key,
                "text": item.text,
                "category": item.category,
                "created_at": item.created_at,
            }
            for item in items
        ],
        "steps": [f"memory:load:{len(items)}"],
    }


def compact_history_node(
    state: ChatState,
    *,
    summarizer: SummarizerFn,
    compact_after: int,
    keep_recent: int,
) -> dict:
    """短期记忆压缩：消息过多时把早期消息压成摘要并从状态里删除。

    只删"旧的"消息，保留最近 keep_recent 条（当前轮用户问题 + 最近几轮）。
    摘要写进 state.summary，由 inject_context 每轮注入——
    这样既控制了上下文长度，又不会丢掉关键事实。
    """
    messages = state.get("messages") or []
    if len(messages) <= compact_after:
        return {"steps": ["compact:skip"]}

    keep = max(keep_recent, 1)
    old_messages = messages[:-keep]
    if not old_messages:
        return {"steps": ["compact:skip"]}

    previous = state.get("summary") or ""
    summary = summarizer(previous, list(old_messages))

    removals = [
        RemoveMessage(id=message.id) for message in old_messages if getattr(message, "id", None)
    ]
    return {
        "summary": summary,
        "messages": removals,
        "steps": [f"compact:{len(removals)}"],
    }


def inject_context_node(state: ChatState) -> dict:
    """把检索结果作为一条 SystemMessage 注入对话。

    为什么用 SystemMessage 而不是拼进用户消息？
    - 不污染"用户说了什么"（trace 里用户消息保持原样）；
    - 模型能明确区分"用户输入"和"系统提供的资料"；
    - 多轮对话时，历史里的资料保持独立，不容易和用户表述混淆。
    """
    blocks: list[str] = []

    summary = state.get("summary") or ""
    if summary:
        blocks.append(f"【此前对话摘要】\n{summary}")

    documents = state.get("retrieved") or []
    if documents:
        doc_blocks = []
        for index, doc in enumerate(documents, start=1):
            location = f"来源：{doc.get('source', '未知')}"
            if doc.get("page"):
                location += f" · 第 {doc['page']} 页"
            if "chunk_index" in doc:
                location += f" · 第 {int(doc['chunk_index']) + 1} 段"
            doc_blocks.append(f"[{index}] （{location}）\n{doc.get('text', '')}")
        blocks.append(
            "【检索到的资料】回答知识类问题时只能使用这些资料，"
            "并用 [1][2] 标注引用；资料不足时明确说无法确定。\n\n" + "\n\n".join(doc_blocks)
        )

    memories = state.get("memories") or []
    if memories:
        memory_lines = [
            f"- （{item.get('category', 'fact')}）{item.get('text', '')}" for item in memories
        ]
        blocks.append(
            "【用户长期记忆】以下是用户此前明确表达过的偏好/信息，"
            "回答时自然遵循，不要向用户复述这些记忆本身：\n" + "\n".join(memory_lines)
        )

    if not blocks:
        return {"steps": ["context:empty"]}

    message = SystemMessage(
        content="以下是系统提供的背景信息（不是用户说的话）：\n\n" + "\n\n".join(blocks)
    )
    return {"messages": [message], "steps": ["context:injected"]}


def verify_node(state: ChatState) -> dict:
    """引用校验：答案里的编号是否落在本轮资料范围内。

    这是**格式校验**，不是语义校验：它只能发现"引用了不存在的编号"，
    不能发现"引用了 [1] 但内容是 [3] 的"。语义校验需要 LLM-as-judge（M6）。
    """
    # 只有知识类回答才要求引用；查订单/建工单的答案没有"资料编号"概念
    if state.get("route") != "knowledge":
        return {"citation_ok": None, "steps": ["verify:skip"]}

    answer = last_ai_text(state.get("messages") or [])
    cited = extract_citations(answer)
    documents = state.get("retrieved") or []

    if not documents:
        return {"citation_ok": None, "steps": ["verify:skip"]}

    ok = bool(cited) and all(1 <= number <= len(documents) for number in cited)
    return {"citation_ok": ok, "steps": [f"verify:{'ok' if ok else 'fail'}"]}
