"""对话编排：一条提问从意图到收尾的全部业务步骤

本层不碰 HTTP、不碰 SSE：只产出领域事件（名字沿用契约里的 6 种），
由 api 层负责编号、序列化与心跳。换传输方式（WebSocket、长轮询）时这里不用动。
"""

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime

from app.config import settings
from app.intent import AUTO_TICKET_CONFIDENCE, INTENT_THRESHOLD
from app.llm.deepseek import StreamResult, stream_completion
from app.retrieval.bm25 import search
from app.service.confidence import answer_confidence
from app.service.intent import intent_confidence, looks_like_help
from app.tools.order import find_order_no, lookup_order
from app.tools.ticket import create_ticket


@dataclass(frozen=True)
class DomainEvent:
    """一条待序列化的事件：name 与 payload 就是契约里的 event 与 data"""

    name: str
    payload: dict[str, object]


@dataclass
class AnswerStats:
    """一次回答的收尾统计，只给上层打日志用，不进事件契约

    用可变对象从生成器里带出来：异步生成器不能 return 值，
    而这个统计要等流跑完才有，跟 StreamResult 是同一套做法。
    """

    model: str = ""
    chunk_count: int = 0
    tokens: int = 0
    usage_received: bool = False
    duration_ms: int = 0
    confidence: int = 0
    intent_confidence: float = 0.0


async def stream_answer(
    prompt: str,
    answer_id: str,
    started_at: datetime,
    stats: AnswerStats,
    conversation_id: str | None = None,
    broken_after_chunks: int = -1,
) -> AsyncIterator[DomainEvent]:
    """编排一条提问，按契约顺序产出领域事件

    顺序固定：start → tool(search running) → citation×N → tool(search success)
    → [tool(get_order) running/success] → [tool(create_ticket) running/success]
    → delta×N → done。citation 必须全部早于第一个 delta，前端才能先挂来源卡片。
    """
    # 意图分与检索无关，先算好：订单工具的门槛用它，done 事件也要带出去
    intent_score = intent_confidence(prompt)
    stats.intent_confidence = intent_score

    yield DomainEvent(
        "start",
        {
            "answerId": answer_id,
            "model": settings.deepseek_model,
            "createdAt": started_at.isoformat(),
        },
    )

    # 检索占位：先发 running，把首字到达前的一两秒空档变成可见的「正在检索」
    tool_id = f"{answer_id}-search"
    search_started = time.monotonic()
    yield DomainEvent(
        "tool",
        {
            "id": tool_id,
            "name": "search_knowledge",
            "status": "running",
            "arguments": {"query": prompt, "top_k": 5},
            "startAt": datetime.now(UTC).isoformat(),
        },
    )

    # 真实检索：BM25 召回，命中几条发几条 citation
    citations = search(prompt)
    # 检索耗时只算 search 本身；语料小、常在 1ms 内完成，实测为 0 时兜底成 1，
    # 避免前端把 0 读成「未测量」
    retrieval_ms = max(1, int((time.monotonic() - search_started) * 1000))
    for item in citations:
        # 块 id 只保证块内唯一，加 answerId 前缀避免跨请求撞 id
        chunk_id = item["id"]
        # 引用体去掉块 id，其余字段原样透传
        citation_body = {key: value for key, value in item.items() if key != "id"}
        yield DomainEvent("citation", {"id": f"{answer_id}-{chunk_id}", **citation_body})

    # 回答置信度：只看检索结果，先算好——分流要用它，done 事件也要发它
    confidence = answer_confidence(citations)
    stats.confidence = confidence

    # 工具结束必须与 running 用同一个 id，前端按 id 覆盖同一张卡片
    yield DomainEvent(
        "tool",
        {
            "id": tool_id,
            "name": "search_knowledge",
            "status": "success",
            "arguments": {"query": prompt, "top_k": 5},
            "result": {
                "hits": len(citations),
                # 零命中时没有最高分，给 0 而不是 null，前端按数字处理
                "topScore": citations[0]["score"] if citations else 0,
            },
            "durationMs": retrieval_ms,
        },
    )

    # 工具分段耗时先置 0：本次没调用该工具就是 0，done 的四段要能相加对上总耗时
    order_ms = 0
    ticket_ms = 0

    # 订单查询：命中订单号才发，位置固定在检索之后、首个 delta 之前
    order_no = find_order_no(prompt)
    if order_no is not None and intent_score >= INTENT_THRESHOLD:
        order_tool_id = f"{answer_id}-order"
        order_started = time.monotonic()
        yield DomainEvent(
            "tool",
            {
                "id": order_tool_id,
                "name": "get_order",
                "status": "running",
                "arguments": {"orderNo": order_no},
                "startAt": datetime.now(UTC).isoformat(),
            },
        )

        # 查不到也发 success：工具没查到是正常结果，不是故障
        order_result = lookup_order(order_no)
        order_ms = max(0, int((time.monotonic() - order_started) * 1000))
        yield DomainEvent(
            "tool",
            {
                "id": order_tool_id,
                "name": "get_order",
                "status": "success",
                "arguments": {"orderNo": order_no},
                "result": order_result.as_payload(),
                "durationMs": order_ms,
            },
        )

    # 分流：低置信度自动转人工。位置与订单一样固定在首个 delta 之前
    # 无引用时要求句子本身像求助，挡住「你好」这类寒暄；有引用但弱相关时看意图分
    should_ticket = looks_like_help(prompt) if not citations else intent_score >= INTENT_THRESHOLD

    if confidence < AUTO_TICKET_CONFIDENCE and should_ticket:
        ticket_tool_id = f"{answer_id}-ticket"
        ticket_started = time.monotonic()
        yield DomainEvent(
            "tool",
            {
                "id": ticket_tool_id,
                "name": "create_ticket",
                "status": "running",
                "arguments": {"prompt": prompt, "confidence": confidence},
                "startAt": datetime.now(UTC).isoformat(),
            },
        )

        # 同一会话同一问题复用既有工单，result.reused 会告诉前端是新建还是命中
        ticket_result = create_ticket(prompt, conversation_id)
        ticket_ms = max(0, int((time.monotonic() - ticket_started) * 1000))
        yield DomainEvent(
            "tool",
            {
                "id": ticket_tool_id,
                "name": "create_ticket",
                "status": "success",
                "arguments": {"prompt": prompt, "confidence": confidence},
                "result": ticket_result,
                "durationMs": ticket_ms,
            },
        )

    result = StreamResult()
    async for piece in stream_completion(prompt, result):
        if result.chunk_count == broken_after_chunks:
            # 模拟上游中途失败：走 error 事件而不是断连，前端才能显示原因
            yield DomainEvent("error", {"message": "模型服务响应超时"})
            return

        yield DomainEvent("delta", {"text": piece})

    duration_ms = int((datetime.now(UTC) - started_at).total_seconds() * 1000)
    # 生成耗时取「总耗时减去其它三段」的余量：模型首字延迟也属于用户等生成的时间，
    # 只从首个 delta 算起会凭空少掉几百毫秒，四步之和就对不上总耗时（PRD 要求误差 ≤100ms）
    generation_ms = max(1, duration_ms - retrieval_ms - order_ms - ticket_ms)

    # 统计先落好，done 交出去之后客户端随时可能断开，上层要能据此打正常收尾的日志
    stats.model = result.model or settings.deepseek_model
    stats.chunk_count = result.chunk_count
    stats.tokens = result.completion_tokens
    stats.usage_received = result.usage_received
    stats.duration_ms = duration_ms

    yield DomainEvent(
        "done",
        {
            "confidence": confidence,
            "intentConfidence": intent_score,
            "model": stats.model,
            "durationMs": duration_ms,
            "tokens": result.completion_tokens,
            # 质量行四步链路的分段耗时，四段之和约等于上面的 durationMs
            "breakdown": {
                "retrievalMs": retrieval_ms,
                "orderMs": order_ms,
                "ticketMs": ticket_ms,
                "generationMs": generation_ms,
            },
        },
    )