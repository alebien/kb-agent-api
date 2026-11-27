"""订单查询：识别订单号、查本地订单表，出口只给掩码号码"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

# 订单号形态 SO-八位日期-四位序号，只做识别、不判断真伪
ORDER_NO_PATTERN = re.compile(r"SO-\d{8}-\d{4}")

# 按本文件位置推算订单表路径，不依赖启动时的工作目录
ORDERS_PATH = Path(__file__).parents[2] / "data" / "orders.json"

# 进程内订单表缓存，键为订单号；语料量小，不做热更新
_orders_cache: dict[str, dict] | None = None


def find_order_no(prompt: str) -> str | None:
    """返回提问里第一个订单号，没有则 None"""
    match = ORDER_NO_PATTERN.search(prompt)
    return match.group(0) if match else None


def load_orders() -> dict[str, dict]:
    """读订单表并按订单号建索引，首次读盘后驻留内存"""
    global _orders_cache
    if _orders_cache is None:
        raw = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
        _orders_cache = {item["orderNo"]: item for item in raw}
    return _orders_cache


def mask_phone(phone: str | None) -> str:
    """号码掩码：留首 3 尾 4；形态不符就整体打码，避免漏出半截"""
    if not phone or len(phone) != 11:
        return "***"
    return f"{phone[:3]}****{phone[-4:]}"


@dataclass(frozen=True)
class OrderView:
    """一次查单的结果，内部用 Python 写法，出口用契约写法

    frozen 是有意的：查单结果发出去以后不该被上游改动，
    工具链路要能解释「这条事件里到底是什么」，先冻住再说
    """

    order_no: str
    found: bool = False
    status: str | None = None
    masked_phone: str | None = None

    def as_payload(self) -> dict[str, object]:
        """转成 SSE 事件里的 result，键名与顺序跟改造前逐字节一致

        查不到时只给 orderNo + found：这两个键必须区分「没有这个字段」
        与「字段是 null」，前端按有没有来判断，别补 null
        """
        payload: dict[str, object] = {"orderNo": self.order_no}
        if self.found:
            payload["status"] = self.status
            payload["maskedPhone"] = self.masked_phone
        payload["found"] = self.found
        return payload


def lookup_order(order_no: str) -> OrderView:
    """查单：查不到也返回同结构结果，调用方据此发 success 而非 error"""
    order = load_orders().get(order_no)
    if order is None:
        return OrderView(order_no=order_no)
    return OrderView(
        order_no=order["orderNo"],
        found=True,
        status=order["status"],
        masked_phone=mask_phone(order.get("phone")),
    )
