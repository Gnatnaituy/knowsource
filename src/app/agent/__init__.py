"""Agent 层（M3 完成）。

business.py   模拟业务后台：订单 / 工单（可注入替身，方便测试）
tools.py      三个工具：search_knowledge_base / get_order_status / create_ticket
prompts.py    Agent system prompt（工具路由规则 + 回答规则）
assistant.py  create_agent + middleware（PII / 限流 / 重试 / 摘要）+ run_turn
"""
