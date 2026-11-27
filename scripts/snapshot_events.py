"""事件序列快照：只记事件名与工具态，连续 delta 压成一条，用于分层前后对拍

用法：
    .venv\\Scripts\\python.exe scripts\\snapshot_events.py > after.txt
    # 换 BASE_URL 指向不同端口的实例，可同时抓新旧两版对比
"""

import asyncio
import os

import httpx

BASE_URL = os.getenv("SNAPSHOT_BASE_URL", "http://127.0.0.1:8000")

# 6 条基线：覆盖强引用、弱引用、订单工具、零引用建单、寒暄不建单、纯求助
PROMPTS = [
    "电子发票什么时候能开出来",
    "按摩仪拆封了能退吗",
    "订单 SO-20261118-0007 到哪了",
    "你们竞品是谁",
    "你好",
    "我要投诉",
]

# 断流场景单独跑，验 error 事件位置
BROKEN_PROMPT = "发票怎么换开"


async def collect(client: httpx.AsyncClient, prompt: str, scenario: str | None = None) -> list[str]:
    """跑一条提问，返回压缩后的事件名序列（delta 只留一条占位）"""
    url = f"{BASE_URL}/api/chat"
    params = {"scenario": scenario} if scenario else None
    marks: list[str] = []
    async with client.stream("POST", url, json={"prompt": prompt}, params=params) as resp:
        if resp.status_code != 200:
            return [f"HTTP {resp.status_code}"]

        name = ""
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                name = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            if name == "delta":
                # 文本片数每次都不一样，不参与对拍，只留占位
                if not marks or marks[-1] != "delta":
                    marks.append("delta")
                continue
            if name == "tool":
                import json

                body = json.loads(line[5:].strip())
                marks.append(f"tool:{body.get('name')}:{body.get('status')}")
                continue
            if name == "done":
                import json

                body = json.loads(line[5:].strip())
                breakdown = body.get("breakdown") or {}
                # 四段只比「键在不在」，具体毫秒每次都不同（工具常在 0ms 内返回），不参与对拍
                keys = ",".join(sorted(breakdown))
                marks.append(f"done:confidence={body.get('confidence')}:breakdown={keys}")
                name = ""
                continue
            marks.append(name)
            name = ""
    return marks


async def main() -> None:
    lines: list[str] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for prompt in PROMPTS:
            marks = await collect(client, prompt)
            lines.append(f"## {prompt}")
            lines.extend(f"- {mark}" for mark in marks)
            lines.append("")
        lines.append(f"## [broken] {BROKEN_PROMPT}")
        lines.extend(f"- {mark}" for mark in await collect(client, BROKEN_PROMPT, "broken"))
    print("\n".join(lines))


asyncio.run(main())