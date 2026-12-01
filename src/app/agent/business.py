"""模拟业务后台：订单与工单。

=== 为什么要单独做一层"业务后台"，而不是在工具函数里直接写死数据？ ===

1. **工具 = 适配层**：它把"内部系统的能力"翻译成模型能调用的形式。
   数据从哪来（数据库/HTTP API/内存）是业务后台的事，换实现不影响 agent。
2. 可测试：测试里注入一个只有 A123 订单、或者故意抛错的后台，就能覆盖
   "查不到订单""后台超时"等分支，不用启动真实系统。
3. 真实工程里，这里会是 `GET /orders/{id}`、`POST /tickets` 的 HTTP 客户端，
   而工具层负责超时、重试、错误信息格式化。

本文件用 fixtures 里的 JSON 模拟订单数据，工单保存在进程内存里。
M4 会把"创建工单"变成需要人工审批的动作；M6 可换成真正的数据库/工单系统。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

ORDERS_FIXTURE = "data/fixtures/business/orders.json"


class BusinessError(Exception):
    """业务后台的可预期错误（订单不存在、状态不允许等）。"""


class OrderNotFound(BusinessError):
    pass


@dataclass(frozen=True)
class OrderItem:
    name: str
    qty: int


@dataclass(frozen=True)
class Order:
    order_id: str
    status: str
    carrier: str | None
    tracking_no: str | None
    items: list[OrderItem]
    amount: float
    created_at: str
    estimated_delivery: str | None
    latest_event: str

    def summary(self) -> str:
        items = "、".join(f"{item.name}×{item.qty}" for item in self.items)
        lines = [
            f"订单号：{self.order_id}",
            f"状态：{self.status}",
            f"商品：{items}（合计 ¥{self.amount:.2f}）",
            f"下单时间：{self.created_at}",
        ]
        if self.carrier:
            lines.append(f"承运商：{self.carrier}（运单号 {self.tracking_no}）")
        if self.estimated_delivery:
            lines.append(f"预计送达：{self.estimated_delivery}")
        lines.append(f"最新物流：{self.latest_event}")
        return "\n".join(lines)


@dataclass
class Ticket:
    ticket_id: str
    order_id: str
    issue: str
    priority: str
    status: str
    created_at: str


@dataclass
class BusinessBackend:
    """内存版业务后台。生产环境替换为 HTTP 客户端即可。"""

    orders: dict[str, Order] = field(default_factory=dict)
    tickets: list[Ticket] = field(default_factory=list)

    @classmethod
    def from_fixture(cls, path: str | Path | None = None) -> BusinessBackend:
        from app import ROOT_DIR

        fixture = Path(path) if path else ROOT_DIR / ORDERS_FIXTURE
        raw = json.loads(fixture.read_text(encoding="utf-8"))
        orders = {
            item["order_id"]: Order(
                order_id=item["order_id"],
                status=item["status"],
                carrier=item.get("carrier"),
                tracking_no=item.get("tracking_no"),
                items=[OrderItem(**entry) for entry in item.get("items", [])],
                amount=float(item.get("amount", 0)),
                created_at=item.get("created_at", ""),
                estimated_delivery=item.get("estimated_delivery"),
                latest_event=item.get("latest_event", ""),
            )
            for item in raw
        }
        return cls(orders=orders)

    # ------------------------------------------------------------------
    # 订单
    # ------------------------------------------------------------------
    def get_order(self, order_id: str) -> Order:
        key = order_id.strip().upper()
        order = self.orders.get(key)
        if order is None:
            raise OrderNotFound(f"订单 {order_id} 不存在")
        return order

    # ------------------------------------------------------------------
    # 工单
    # ------------------------------------------------------------------
    def create_ticket(self, order_id: str, issue: str, priority: str = "medium") -> Ticket:
        order = self.get_order(order_id)  # 先校验订单存在
        ticket = Ticket(
            ticket_id=self._next_ticket_id(),
            order_id=order.order_id,
            issue=issue.strip(),
            priority=priority,
            status="已创建，待客服处理",
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        self.tickets.append(ticket)
        logger.info("创建工单 %s（订单 %s，优先级 %s）", ticket.ticket_id, order.order_id, priority)
        return ticket

    def _next_ticket_id(self) -> str:
        today = datetime.now(UTC).strftime("%Y%m%d")
        return f"T-{today}-{len(self.tickets) + 1:03d}"

    def update_ticket_status(self, ticket_id: str, status: str) -> dict | None:
        """管理台用：更新工单状态（内存 mock；生产替换为真实后台 API）。"""
        for index, ticket in enumerate(self.tickets):
            if ticket.ticket_id == ticket_id:
                self.tickets[index] = replace(ticket, status=status)
                updated = self.tickets[index]
                return {
                    "ticket_id": updated.ticket_id,
                    "order_id": updated.order_id,
                    "issue": updated.issue,
                    "priority": updated.priority,
                    "status": updated.status,
                    "created_at": updated.created_at,
                }
        return None

    def list_tickets(self) -> list[dict]:
        return [asdict(ticket) for ticket in self.tickets]


@lru_cache(maxsize=1)
def get_backend() -> BusinessBackend:
    """进程级单例：工单在当前进程内累积。"""
    return BusinessBackend.from_fixture()
