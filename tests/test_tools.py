"""工具层锁：订单号识别、手机号掩码、查不到不抛、建单复用

建单复用的测试必须把工单库指到 tmp_path：工单库是运行时数据，
直接写真库会让每跑一次测试就多一条工单，还会把本地演示数据弄脏。
"""

from pathlib import Path

import pytest

import app.tools.ticket as ticket_module
from app.tools.order import find_order_no, lookup_order, mask_phone
from app.tools.ticket import create_ticket


def test_find_order_no():
    assert find_order_no("订单 SO-20261118-0007 到哪了") == "SO-20261118-0007"
    assert find_order_no("我的订单到哪了") is None


def test_mask_phone():
    assert mask_phone("13800005678") == "138****5678"
    # 形态不符就整体打码，不漏半截
    assert mask_phone(None) == "***"
    assert mask_phone("123") == "***"


def test_lookup_order_missing_is_success_shape():
    """查不到也返回同结构结果，只是 found=False；键集合只有两个，不补 null"""
    view = lookup_order("SO-00000000-0000")
    payload = view.as_payload()
    assert view.found is False
    assert payload["found"] is False
    assert set(payload) == {"orderNo", "found"}


def test_lookup_order_found_shape():
    payload = lookup_order("SO-20261118-0007").as_payload()
    assert payload["found"] is True
    assert set(payload) == {"orderNo", "status", "maskedPhone", "found"}
    # 掩码后不应出现完整 11 位号码
    assert "13800005678" not in str(payload)


@pytest.fixture
def temp_tickets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """把工单库指到临时目录，测试结束不污染 data/tickets.json"""
    temp_path = tmp_path / "tickets.json"
    monkeypatch.setattr(ticket_module, "TICKETS_PATH", temp_path)
    return temp_path


def test_create_ticket_reuse_by_conversation(temp_tickets: Path):
    """同会话 + 同问题（标点不同）复用同号；换会话则新号"""
    first = create_ticket("我的快递到哪了？", "conv-1")
    second = create_ticket("我的快递到哪了", "conv-1")  # 归一化后同键

    assert first["reused"] is False
    assert second["reused"] is True
    assert first["ticketNo"] == second["ticketNo"]

    other = create_ticket("我的快递到哪了", "conv-2")
    assert other["ticketNo"] != first["ticketNo"]

    # 库文件确实落在临时目录，而不是仓库 data/
    assert temp_tickets.exists()