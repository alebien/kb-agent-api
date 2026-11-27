"""对话流式接口：只做请求校验、事件编号与 SSE 序列化

业务编排（意图 → 检索 → 置信度 → 工具 → 分流）在 app.service.chat_service，
本层不判断阈值、不查订单、不建单，也不再自己拼 tool 事件体。
"""

import asyncio
import logging
import secrets
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.llm.deepseek import UpstreamError
from app.service.chat_service import AnswerStats, stream_answer
from app.sse import sse_comment, sse_event

logger = logging.getLogger("knoagent.chat")

router = APIRouter()

# 心跳间隔：空闲超过它就补一个注释行，避免网关把长连接当死连接掐掉
HEARTBEAT_INTERVAL_MS = 1200

# 断流模拟位置：scenario=broken 时收到这么多片后中断，用来验 error 事件
# 用固定片数而不是比例：调试开关的行为要可预测，不随上游实际片数漂移
BROKEN_AFTER_CHUNKS = 20


class ChatRequest(BaseModel):
    """对话请求体：字段校验交给 Pydantic，非法输入自动 422 且带字段级说明"""

    # 对应 PRD FR-3-1「单条提问不超过 2000 字」，此前只在输入框限制，直连接口可绕过
    prompt: str = Field(min_length=1, max_length=2000, description="用户提问")
    # 前端上屏用的临时 id，仅用于日志回显与幂等键，真实后端不依赖它
    answerId: str | None = Field(default=None, max_length=128, description="前端临时消息 id")
    # 会话 id：工单复用按「会话 + 提问」判重，缺省时退化为全局同问题复用
    conversationId: str | None = Field(default=None, max_length=128, description="前端会话 id")


@router.post("/api/chat")
async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    """接收提问并流式返回回答，事件顺序 start → tool → citation → tool → delta×N → done"""
    # 校验已由 Pydantic 完成，这里只去掉首尾空白；纯空白按空提问处理
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt 不能为空")

    # 调试开关：前端 SSE 调试面板用它模拟断流，生产环境不会传
    broken = request.query_params.get("scenario") == "broken"
    started_at = datetime.now(UTC)
    # 每次请求独立 id：时间戳只到秒，同秒并发会撞，补 4 位随机后缀
    answer_id = f"srv-{int(started_at.timestamp())}-{secrets.token_hex(2)}"

    async def stream() -> AsyncIterator[str]:
        """异步生成器：编号、保活、区分三种收尾；业务逻辑全在 service"""
        seq = 0
        # 累计已发出的字符数，断开时用来说明「说到哪儿了」
        sent_chars = 0
        # 上一次发心跳的时间点，毫秒
        last_ping_at = time.monotonic() * 1000
        # 是否已把 done 交出去：前端收到 done 会立刻 cancel 连接
        # 靠它区分「正常收尾」与「中途断开」，否则每次成功请求都会打一条断开日志
        sent_done = False
        # 收尾统计由 service 边跑边填，流结束后才可读
        stats = AnswerStats()

        try:
            async for event in stream_answer(
                prompt=prompt,
                answer_id=answer_id,
                started_at=started_at,
                stats=stats,
                conversation_id=payload.conversationId,
                broken_after_chunks=BROKEN_AFTER_CHUNKS if broken else -1,
            ):
                # 序号从 1 起，每条业务事件一个号；心跳注释不占号
                seq += 1
                if event.name == "delta":
                    sent_chars += len(str(event.payload.get("text", "")))
                if event.name == "done":
                    # 先置标记再吐 done：客户端很可能在收到 done 的同一次读取里就断开
                    sent_done = True

                yield sse_event(event.name, event.payload, seq)

                # 断流模拟的 error 之后直接收尾，不再补 done，也不打「正常结束」日志
                if event.name == "error":
                    return

                # 空闲超过阈值就插一条注释行保活，不占用事件序号
                if event.name == "delta":
                    now_ms = time.monotonic() * 1000
                    if now_ms - last_ping_at >= HEARTBEAT_INTERVAL_MS:
                        last_ping_at = now_ms
                        yield sse_comment(f"ping {int(now_ms)}")

            logger.info(
                "回答正常结束 answerId=%s 事件=%d 字符=%d 片数=%d tokens=%d usage=%s 耗时=%dms",
                answer_id,
                seq,
                sent_chars,
                stats.chunk_count,
                stats.tokens,
                stats.usage_received,
                stats.duration_ms,
            )

        except asyncio.CancelledError:
            # 客户端关连接时，Starlette 会取消这个生成器任务，抛的就是它
            if sent_done:
                logger.info("正常结束（done 后客户端关闭连接）answerId=%s 事件=%d", answer_id, seq)
            else:
                logger.warning(
                    "客户端断开 answerId=%s 已发事件=%d 已发字符=%d",
                    answer_id,
                    seq,
                    sent_chars,
                )
            # 必须重新抛出，否则取消信号被吞，uvicorn 会认为任务正常结束
            raise

        except UpstreamError as exc:
            # 上游错误（401、余额不足、超时）属于流内失败，只能发事件，改不了状态码
            # exc 里可能带上游返回体、请求 id、甚至 key 片段，只进日志，绝不给用户看
            logger.warning("上游失败 answerId=%s 原因=%s", answer_id, exc)
            yield sse_event("error", {"message": "模型服务暂不可用，请稍后重试"}, seq + 1)

        except Exception:
            # 兜底：任何未预期异常都要变成 error 事件，否则前端只看到断连、拿不到原因
            logger.exception("生成失败 answerId=%s 事件=%d", answer_id, seq)
            yield sse_event("error", {"message": "生成失败，请稍后重试"}, seq + 1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )